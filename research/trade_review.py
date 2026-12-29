"""Проверка сделок. Один стандартный счёт на вариант, без смешения денег разных прогонов."""
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import random
from statistics import fmean, pstdev
import zlib

from backtesting import horizon, pa_moex, exit_rules, fractal
from backtesting.continuity import Tape
from market_data.snapshots import checksum, digest, encode
from market_data.m5_terms import CHANGES, conditions
from risk.sizing import grid
from research import (blend, blend_plan, exit_report, exit_range, fractal_report, fractal_publish,
                      horizon_extra, horizon_publish, short_lab, short_lab_plan, shorts, short_plan)
from research.exit_data import NAMES, inputs
from research.fractal_study import HOME, Test, file, save
from research.m1 import csv_bytes
from research.pa_moex_publish import HOME as PA, STUDY

SEED = 37878331
DEST = HOME/"review"
REPAIRED = "86ca699470041bbfef7a04fc61dd5b6c00db393e7ddf420e6abe2663bcfa9055"
TITLES = dict(average="Средние 50 и 200",channel="Канал 20 и 10",momentum="Импульс 126",
              mean="Возврат к среднему",strength="Сила за 63 сессии",pullback="Срыв отскока",
              pa_turn="Сигнал разворота")
GATES = dict(both="Слабая акция на падающем рынке",bear="Падающий рынок",open="Без фильтра",
             known="Есть история индекса",weak="Акция слабее индекса")


def read(root, expected):
    report = json.loads((root/"study.json").read_bytes())
    if digest(report)!=expected or report.get("failed"):
        raise ValueError("Непроверенный архив "+root.name)
    return root,report


def account(root,report,t):
    row = report["results"][t.key]
    raw = json.loads(zlib.decompress(file(root,t).read_bytes()))
    if digest(raw)!=row["proof"] or digest(raw["days"])!=row["daily_proof"]:
        raise ValueError(t.key)
    return raw


def legacy(rows):
    """В раннем длинном счёте право связано с владельцем на начало дня."""
    owners, stops = {},{}
    result = []
    for day in rows:
        events = []
        for e in day["events"]:
            kind,s = e["kind"],e.get("symbol")
            if kind=="order" and "stop" in e:
                stops[s] = e["stop"]
            if kind=="right":
                events.append(dict(e,kind="dividend",source=owners[s],side=1))
            if kind in ("buy","sell"):
                if kind=="buy":
                    owners[s] = e["source"]
                events.append(dict(e,kind="entry" if kind=="buy" else "exit",side=1,stop=stops[s]))
        result.append(dict(day=day["day"],events=events))
    return dict(days=result)


def portfolios():
    # Именованные самостоятельные стратегии и зеркальные правила.
    original = shorts.load()
    named = ("average","channel","momentum","mean","strength")
    for direction in ("long","short","both"):
        for name in named if direction!="both" else short_plan.OPTIONS:
            t = short_plan.Case("all",name,"investor",side=direction)
            q = shorts.saved(original["registration"],t)
            if digest(q["days"])!=original["results"][t.key]["daily_proof"]:
                raise ValueError(t.key)
            family = dict(long="Покупки",short="Зеркальные шорты",both="Обе стороны")[direction]
            title = TITLES.get(name,"Средние и канал с фильтром корреляции" if name=="filtered" else
                               " + ".join(TITLES[m] for m in blend_plan.MODELS[t.model]))
            yield family,name,title,t.key,q
    report = short_lab.load()
    for gate,label in GATES.items():
        t = short_lab_plan.Trial("all","investor",name=gate,side="short")
        raw = short_lab.saved(report["registration"],t)
        if digest(raw["days"])!=report["results"][t.key]["daily_proof"]:
            raise ValueError(t.key)
        yield "Срыв отскока",gate,label,t.key,raw
    prior = blend.load()
    for name,models in blend_plan.MODELS.items():
        if len(models)<2:
            continue
        t = blend_plan.Trial("all",name)
        rows = blend.saved(prior["registration"],t)
        if digest(rows)!=prior["results"][t.key]["daily_proof"]:
            raise ValueError(t.key)
        yield "Комбинации М7",name," + ".join(TITLES[m] for m in models),t.key,legacy(rows)
    normal = read(PA/(PA/"registration").read_text(),STUDY)
    repaired, = [read(p.parent,REPAIRED) for p in PA.glob("*/study.json")
                 if digest(json.loads(p.read_bytes()))==REPAIRED]
    for name,label in {**pa_moex.LABELS,"morning":"8Ч с переносом на утро"}.items():
        case = "morning" if name=="morning" else "repair" if name in pa_moex.INTRADAY else "base"
        t = Test("all","investor",version="8H" if case=="morning" else name,case=case)
        yield "Price Action",name,label,t.key,account(*(normal if case=="base" else repaired),t)
    first = horizon_extra.primary()
    h = horizon_extra.HOME
    revised = read(h/(h/"index").read_text(),horizon_publish.CHECK)
    addon = read(h/(h/"addon").read_text(),horizon_publish.EXTRA)
    for name,label in {**horizon.LABELS,"basket":"Контроль с PA и покупками VCP"}.items():
        t = Test("all","investor",version=name)
        group = addon if name=="basket" else revised if t.key in revised[1]["results"] else first
        yield "H1",name,label,t.key,account(*group,t)
    for family,labels,archive in [("H2",exit_rules.RULES,exit_report.read()),("H3",fractal.RULES,fractal_report.read())]:
        for name,label in labels.items():
            t = Test("all","investor",version=name)
            yield family,name,label,t.key,account(*archive,t)
    root,report = exit_range.read()
    key = Test("all","investor",version="vcp").key
    yield "Топ-30 Мосбиржи","vcp","VCP на минутах",key,dict(days=exit_range.load(root,key,report["results"][key]))
    wide = fractal_publish.load("wide.z",fractal_publish.WIDE)
    for m in ("add","even","steps","four","eight"):
        k = Test("all","investor",version=m).key
        q = fractal_publish.load(wide["root"]+"/"+digest(k)+".z",wide["results"][k]["proof"])
        yield "Топ-30 Мосбиржи",m,fractal.RULES[m]+" на часах",k,q


def explain(family,name,model,side,d,panel):
    up = side==1
    if model=="average":
        return "Средняя за 50 дней пересекла 200-дневную "+("снизу вверх." if up else "сверху вниз.")
    if model=="channel":
        return "Закрытие за "+("верхней" if up else "нижней")+" границей канала предыдущих 20 свечей."
    if model=="momentum":
        return "Цена закрытия стала "+("выше" if up else "ниже")+" цены 126 дневных свечей назад."
    if model=="mean":
        return "После выхода за "+("нижнюю" if up else "верхнюю")+" границу двух стандартных отклонений цена вернулась внутрь диапазона."
    if model=="strength":
        return "При пересмотре за 63 сессии акция попала в тройку "+("лидеров." if up else "отстающих.")
    if model=="pullback":
        gate = name if family=="Срыв отскока" else "both"
        return "Отскок сорвался. Закрытие ниже минимума прошлой свечи и средней за 20 дней. "+GATES[gate]+"."
    if model!="pa_turn":
        raise ValueError(model)
    if family=="Price Action":
        return {"rs":"Разворот PA совпал с относительной силой к IMOEX2.",
            "fail":"Ложный выход за границу 20 дней с возвратом внутрь.",
            "fixed":"Цена пробила неизменную границу после внутренней свечи.",
            "move":"Пробой после внутренней свечи. До входа граница могла сдвигаться.",
            "early":"Раннее подтверждение разворота PA до обычного выхода за край.",
            "turn":"Дневной экстремум и встречное движение подтвердили разворот PA."}.get(name,
            "Дневной разворот PA в кластере Фибоначчи.")
    if family=="Топ-30 Мосбиржи" and name=="vcp":
        return "Три сужения диапазона и пробой 15 дней на повышенном объёме."
    if family=="H1":
        row = panel.get(d,{}).get("SBER",{})
        if name in ("rank","regime"):
            return "Попадание в крайние 20% по силе к IMOEX2 за 120 сессий."+(" Совпал режим рынка." if name=="regime" else "")
        if name in ("turn","large","small","chain","chain_add"):
            return "Дневной PA. "+dict(turn="Подтверждён разворот у края.",large="Совпали 8Ч и 4Ч.",
                small="Вход подтверждён на 2Ч и 1Ч.",chain="Совпали 8Ч, 4Ч, 2Ч и 1Ч.",
                chain_add="Свободное место и подтверждение от 8Ч до 1Ч.")[name]
        if name not in ("base","add","basket"):
            descriptions = dict(vcp="Пробой после трёх сужений диапазона на растущем объёме",
                                avwap="Возврат за средневзвешенную цену от экстремума",
                                retest="Возврат к уровню и отбой после пробоя")
            pattern = name.split("_")[0]
            why = descriptions.get(pattern) or ". ".join(v for k,v in descriptions.items() if row.get(k)==side)
            if name.endswith(("_fib","_pa")) or name=="joined":
                why += ". Подтвердил PA"+(" в зоне Фибоначчи" if name.endswith("_fib") else "")
            if name.startswith("ranked"):
                why += ". Совпали сила и режим рынка"
            return why+"."
    return "Дневной разворот PA в кластере Фибоначчи при свободном месте."


def clarify(r, history, pa):
    """Подставляет только условия, которые можно подтвердить по закрытым дневным барам."""
    rows, index = history
    i = index[r["signal"]]
    priors = rows[:i]
    side = r["side"]
    def value(n):
        return f"{n:.2f}".replace(".",",")
    if r["model"]=="channel":
        limit = (max if side>0 else min)(x["high" if side>0 else "low"] for x in priors[-20:])
        r["entryWhy"] += " Край "+value(limit)+" ₽."
    elif r["model"]=="momentum":
        r["entryWhy"] += " Тогда было "+value(priors[-126]["close"])+" ₽."
    elif r["model"]=="average":
        fast,slow = [fmean(x["close"] for x in rows[i+1-n:i+1]) for n in (50,200)]
        r["entryWhy"] += " Средние "+value(fast)+" и "+value(slow)+" ₽."
    elif r["model"]=="mean":
        prior = [side*x["close"] for x in rows[i-21:i-1]]
        mid = fmean(prior)
        edge = mid-2*pstdev(prior)
        r["entryWhy"] += " Граница "+value(edge*side)+" ₽."
        if r["code"]=="Сигнал":
            for j in range(i+1,min(len(rows),i+11)):
                px = side*rows[j]["close"]
                if px>=mid or px<edge or j-i>=10:
                    r["why"] = ("Достигнута средняя "+value(mid*side)+" ₽." if px>=mid else
                                "Цена снова вышла за границу "+value(edge*side)+" ₽." if px<edge else
                                "Истёк лимит удержания в 10 дневных свечей.")
                    break
    if r["entryWhy"].startswith("Пробой VCP на свободном"):
        note = pa.get(r["signal"],{}).get("SBER")
        if note and note["pa"] and note["zone"] and not note["excluded"]:
            r["entryWhy"] = "Дневной разворот PA в кластере Фибоначчи при свободном месте."


def supplement(family,name,side,missing,data,prefix):
    # Никакой замены исходного счёта. Только отдельный пример из готового архива.
    if family not in ("Покупки","Зеркальные шорты","Обе стороны"):
        return None
    study = shorts.load()
    for sizing in ("rules","capacity"):
        for period in ("B","A","2022"):
            t = short_plan.Case(period,name,"investor",side=side,sizing=sizing)
            if t.key not in study["results"] or side=="long" and sizing=="capacity":
                continue
            raw = shorts.saved(study["registration"],t)
            if digest(raw["days"])!=study["results"][t.key]["daily_proof"]:
                raise ValueError(t.key)
            by = defaultdict(list)
            for row in raw["days"]:
                for e in row["events"]:
                    if e.get("symbol")=="SBER" and e["kind"] in ("entry","exit","dividend","borrow"):
                        by[e["source"]].append((row["day"]+" "+e["time"],e))
            candidates = []
            for src,events in sorted(by.items()):
                r = summarize(family,name,prefix+"-X-"+src.replace("/","-"),events,[],data)
                if r and r["net"]*missing>0:
                    r["extra"] = t.key
                    candidates.append(r)
            if candidates:
                return random.Random(f"{SEED}/{family}/{name}/{missing}").choice(candidates)
    return None


def close_reason(family,name,model,side,reason,turn):
    if reason=="Защита":
        return "SL","Цена коснулась защиты. Исполнение по доступной цене после касания."
    if reason=="Срок":
        return "Срок","Наступил срок обязательного выкупа шорта."
    if reason=="Обеспечение":
        return "Риск","Нехватка обеспечения потребовала закрытия шорта."
    if reason.startswith("PA"):
        return "PA","Встречный Price Action на "+(reason.split()[-1] if " " in reason else
                  {"8H":"8Ч","4H":"4Ч","2H":"2Ч","morning":"8Ч"}.get(name,"1Д"))+"."
    if reason!="Сигнал":
        raise ValueError(reason)
    if name=="ride" and turn:
        return "Разворот","После 2R движение закончилось по признаку «"+turn+"»."
    if model=="pa_turn":
        return "Срок","Истёк лимит удержания сигнала в пять основных сессий."
    return "Сигнал",dict(channel="Закрытие вышло за противоположный край канала за 10 дней.",
        average="Пересечение средних 50 и 200 в обратную сторону.",
        momentum="Импульс за 126 дней перестал подтверждать направление.",
        mean="Возврат к средней, повторный выход за границу или истечение 10 дней.",
        strength="При очередном пересмотре акция покинула выбранную тройку.",
        pullback="Закрытие достигло максимума сигнальной свечи или превысило его.")[model]


def summarize(family,name,sequence,events,moves,data):
    entries = [(stamp,e) for stamp,e in events if e["kind"]=="entry"]
    exits = [(stamp,e) for stamp,e in events if e["kind"]=="exit"]
    quantity = sum(x["quantity"] for _,x in entries)
    if not entries:
        raise ValueError("Нельзя восстановить вход")
    sold = sum(x["quantity"] for _,x in exits)
    if sold<quantity:
        return None
    stamp, first = entries[0]
    last, close = exits[-1]
    s, side, owner = first["symbol"],first["side"],first["model"]
    signal = first["source"].split("/")[1]
    if sold!=quantity or signal>=stamp[:10] or last<=stamp:
        raise ValueError(first["source"])
    fills = [dict(time=t,action=e["reason"],quantity=e["quantity"],price=float(e["price"]),
                  fee=float(e["fee"]),stop=float(e["stop"])) for t,e in entries+exits]
    levels = [dict(at=stamp,price=float(first["stop"]),trigger="При входе",center=None,known=None)]
    turn = None
    scheduled = list(moves)
    if family!="Топ-30 Мосбиржи" or name=="vcp":
        for code,_,day,kind,_,_ in CHANGES:
            if code==s and kind=="tick" and stamp[:10]<day<=last[:10]:
                scheduled.append(dict(kind="grid",day=day,time="00:00"))
    for x in sorted(scheduled,key=lambda e:(e["day"],e.get("time",""))):
        if x["kind"]=="grid":
            stop = grid(D(str(levels[-1]["price"])),conditions(s,x["day"])[1],up=side<0)
            if float(stop)!=levels[-1]["price"]:
                levels.append(dict(at=x["day"]+" 00:00",price=float(stop),trigger="Смена шага цены",
                                   center=None,known=None))
            continue
        if x["kind"]=="turn":
            turn = x["cause"]
            continue
        when = x["day"]+" "+x["time"]
        frame = x.get("frame")
        if (not stamp<when<=last or when==last and (not x.get("known") or close["reason"]!="Срок")
                or side*(float(x["stop"])-levels[-1]["price"])<=0):
            raise ValueError((first["source"],x))
        if frame:
            meaning = "Фрактал "+("1Д" if frame==24 else str(frame)+"Ч")
        else:
            meaning = dict(atr="Два ATR",trail="Два процента",steps="Ступень R",half="Достигнуто 0,5R").get(name,"Достигнуто 1R")
        levels.append(dict(at=when,price=float(x["stop"]),trigger=meaning,known=x.get("known"),center=x.get("center")))
    final_stop = levels[-1]["price"] if family=="Комбинации М7" else float(close["stop"])
    if levels[-1]["price"]!=final_stop:
        raise ValueError(("Стоп",s,signal,name,levels[-1],final_stop))
    fees = sum(D(e["fee"]) for _,e in entries+exits)
    borrow = sum(D(e["amount"]) for _,e in events if e["kind"]=="borrow")
    income = side*sum(D(e["amount"]) for _,e in events if e["kind"]=="dividend")
    def amount(items):
        return sum(D(e["amount"]) for _,e in items)
    def price(items):
        return sum(D(e["price"])*e["quantity"] for _,e in items)
    gross = side*(price(exits)-price(entries))
    net = side*(amount(exits)-amount(entries))+income-borrow
    if abs(gross-fees+income-borrow-net)>D(".005"):
        raise ValueError(("Деньги",sequence,first))
    code,why = close_reason(family,name,owner,side,close["reason"],turn)
    parts = [e for _,e in exits if e["reason"]=="Часть"]
    if parts:
        why = "После 1R закрыта часть позиции. "+why
    row = data["series"][s]
    actual = owner
    if owner=="pa_turn" and family=="H1" and name=="basket" and data["panel"].get(signal,{}).get(s,{}).get("vcp")==1:
        actual = "basket"
    entry_reason = explain(family,name,owner,side,signal,data["panel"]) if s=="SBER" else ""
    if actual=="basket" and s=="SBER":
        entry_reason = "Пробой VCP на свободном месте в общей стратегии с PA."
    return dict(id=sequence,source=first["source"],ticker=s,model=owner,signal=signal,
        side=side,entry=stamp,exit=last,open=float(price(entries)/quantity),close=float(price(exits)/quantity),
        firstSL=levels[0]["price"],lastSL=final_stop,qty=quantity,net=float(net),gross=float(gross),
        income=float(income),fees=float(fees),borrow=float(borrow),code=code,why=why,entryWhy=entry_reason,
        triggerPrice=row[signal][3],entryDay=row[stamp[:10]][:4],exitDay=row[last[:10]][:4],
        fills=fills,stops=levels,partial=sum(e["quantity"] for e in parts),touch=None)


def sample(rows, group, name):
    """Одинаковый архив даёт тот же выбор. Порядок других стратегий на него не влияет."""
    picked = []
    for sign in (1,-1):
        eligible = sorted((r for r in rows if r["ticker"]=="SBER" and sign*r["net"]>0),key=lambda x:x["source"])
        rng = random.Random(f"{SEED}/{group}/{name}/{sign}")
        picked.append(rng.choice(eligible)["id"] if eligible else None)
    return picked


def contact(item,tape,days):
    from bisect import bisect_left, bisect_right
    thresholds = iter(item["stops"][1:])
    change = next(thresholds,None)
    stop = item["firstSL"]
    for d in days[bisect_left(days,item["entry"][:10]):bisect_right(days,item["exit"][:10])]:
        for bar in tape.rows("SBER",d):
            t = d+" "+bar[0]
            if t<item["entry"] or t>=item["exit"]:
                continue
            while change and (change["at"]<t or change["at"]==t and change["known"]):
                stop = change["price"]
                change = next(thresholds,None)
            if (bar[3 if item["side"]>0 else 2]-stop)*item["side"]<=0:
                if stop!=item["lastSL"]:
                    raise ValueError("Раннее касание "+item["id"])
                return t
    raise ValueError("Нет касания "+item["id"])


def build():
    data = inputs()
    rows, groups, samples, whole = [],[],[],[]
    for i,(family,name,label,key,raw) in enumerate(portfolios(),1):
        prefix = f"T{i:03d}"
        by_source, moves = defaultdict(list),defaultdict(list)
        for r in raw["days"]:
            for e in r["events"]:
                if e["kind"] in ("entry","exit","borrow","dividend") and e["symbol"] in NAMES:
                    by_source[e["source"]].append((r["day"]+" "+e["time"],e))
        for x in raw.get("log",[]):
            if x["kind"] in ("move","turn"):
                moves[x["source"]].append(x)
        current = []
        for source,events in by_source.items():
            code = prefix+"-"+source.replace("/","-")
            x = summarize(family,name,code,events,moves[source],data)
            if not x:
                continue
            current.append(x)
            whole.append(x)
            if x["ticker"]=="SBER":
                rows.append(x)
        pair = sample(current,family,name)
        for j,sign in enumerate((1,-1)):
            if not pair[j]:
                extra = supplement(family,name,key.split("/")[3],sign,data,prefix)
                if extra:
                    rows.append(extra)
                    pair[j] = extra["id"]
        samples.extend(k for k in pair if k)
        counts = [sum(r["ticker"]=="SBER" and r["net"]*sign>0 for r in current) for sign in (1,-1)]
        groups.append(dict(id=prefix,family=family,rule=name,label=label,key=key,
            proof=digest(raw["days"]),sample=pair,counts=counts,
            resolution="1Ч" if family=="Топ-30 Мосбиржи" and name!="vcp" else "1М",
            cost="М4" if family=="Комбинации М7" else "Инвестор"))
    if len(set(x["id"] for x in whole))!=len(whole):
        raise ValueError("Повтор сделки")
    from research.fractal_hours import times
    from research.fractal_data import windows
    from market_data.m5_iss import Archive, candles
    from types import SimpleNamespace
    hour = defaultdict(list)
    _,start,end = next(w for w in windows(data) if w[0]=="SBER")
    source = Archive(HOME/"iss",offline=True)
    principal = set(data["dates"])
    for stamp,b in candles(source.get,"SBER",60,start,end).items():
        d,t = stamp[:10],stamp[11:16]
        if d in principal and times(d)[0]<=t<times(d)[1]:
            hour[d].append([t,b["open"],b["high"],b["low"],b["volume"]])
    hourly = SimpleNamespace(rows=lambda s,d:hour.get(d,[]))
    lookup = {g["id"]:g for g in groups}
    hist = [x for x in short_plan.source()[0]["SBER"] if x["valid"]]
    history = hist,{x["date"]:i for i,x in enumerate(hist)}
    patterns = read(PA/(PA/"registration").read_text(),STUDY)[1]["records"]
    with ExitStack() as stack:
        tape = Tape(stack)
        for x in rows:
            clarify(x,history,patterns)
            use_hour = lookup[x["id"][:4]]["resolution"]=="1Ч"
            feed = hourly if use_hour else tape
            if x["code"]=="SL":
                x["touch"] = contact(x,feed,data["dates"])
            for part in x["fills"]:
                bars = feed.rows("SBER",part["time"][:10])
                bar, = [r for r in bars if r[0]==part["time"][11:16]]
                if not bar[3]<=part["price"]<=bar[2] or part["quantity"]*10>bar[4]:
                    raise ValueError("Исполнение "+x["id"])
    bundle = dict(groups=groups,rows=rows,samples=samples,seed=SEED,total=len(whole),
                  daily={k:v[:4] for k,v in data["series"]["SBER"].items()})
    return bundle,whole


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    data, whole = build()
    tag = digest(data)
    root = DEST/tag
    root.mkdir(exist_ok=True)
    save(root/"review.json",encode(data))
    def export(item):
        group = data["groups"][int(item["id"][1:4])-1]
        info = dict(Группа=group["family"],Стратегия=group["label"],Счёт=item.get("extra",group["key"]),Тариф=group["cost"])
        row = {k:v for k,v in item.items() if k not in ("stops","entryDay","exitDay","fills","extra")}
        if item["ticker"]!="SBER":
            row.pop("touch")
            row.pop("entryWhy")
        return dict(**info,**row,SL=[s["price"] for s in item["stops"]],
                    Время_SL=[s["at"] for s in item["stops"]],Исполнения=item["fills"])
    save(root/"seven.csv",csv_bytes([{k:v for k,v in export(x).items() if k not in ("entryWhy","touch")} for x in whole]))
    save(root/"sber.csv",csv_bytes([export(x) for x in data["rows"]]))
    save(root/"stops.csv",csv_bytes([dict(id=x["id"],SL=n,**q) for x in data["rows"]
                                    for n,q in enumerate(x["stops"],1)]))
    save(root/"files.json",encode({s:checksum(root/s) for s in ("seven.csv","sber.csv","stops.csv")}))
    marker = DEST/("published-"+tag)
    save(marker,tag.encode())
    marker.replace(DEST/"published")
    print(tag,len(data["groups"]),len(data["samples"]),len(data["rows"]),len(whole))
    print([(g["id"],g["label"],g["counts"]) for g in data["groups"] if not all(g["sample"])])


if __name__=="__main__":
    run()
