"""H6. Пять независимых от рабочего счёта наблюдений по первым закрытым снимкам М5."""
from collections import defaultdict
from datetime import datetime, date, timedelta
from math import log
import json
import sys

from market_data.m5_iss import Archive, rows
from market_data.snapshots import ROOT, digest, encode, now
from backtesting.management import account
from research import exit_forward as h2, fractal_paper as h3
from research.adaptive_data import label, context
from research.exit_data import inputs as daily_data, NAMES
from research.exit_wide import ISSUER
from research.fractal_signals import decisions
from research.m1 import save
from research.management_data import HOME, PROTOCOL, ROUTE, inputs, check
from risk.shorts import allowed, fraction
from trend_models.price_action import candles
from trend_models.protect import snapshots
from trend_models.management import LIVE

FOLDER = ROOT / "data/journals/m678/management_paper"


def rules():
    paths = ("trend_models/management.py","backtesting/management.py","backtesting/adaptive_exit.py",
             "research/management_forward.py","research/fractal_signals.py","research/adaptive_data.py")
    return digest([(ROOT/path).read_text(encoding="utf8") for path in paths])


def enable(folder=FOLDER):
    check()
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"active.json").exists():
        previous,history = h2.journal()
        t = now()
        # Если сессия уже закрыта, её результат остаётся только для подготовки.
        cutoff = t.date()-timedelta(days=int(t.hour<18))
        plan = dict(version=1,protocol=PROTOCOL,created=t.isoformat(),rules=rules(),
             after=max([cutoff.isoformat(),previous["after"],*[x["day"] for x in history]]),
             h2=digest(previous),m5=previous["m5"],models=list(LIVE),symbols=list(NAMES),
             capital=100000,tariff="investor")
        save(folder/"active.json",encode(dict(plan=plan,proof=digest(plan))))
    return journal(folder)[0]


def journal(folder=FOLDER):
    check()
    saved = json.loads((folder/"active.json").read_bytes())
    plan = saved["plan"]
    parent = digest(plan)
    if (saved["proof"]!=parent or plan["protocol"]!=PROTOCOL or plan["version"]!=1
            or plan["models"]!=list(LIVE) or plan["rules"]!=rules()
            or plan["capital"]!=100000 or plan["symbols"]!=list(NAMES) or plan["tariff"]!="investor"):
        raise ValueError("Изменены правила или регистрация H6")
    records = []
    for file in sorted(folder.glob("????-??-??.json")):
        r = json.loads(file.read_bytes())
        if (r["parent"]!=parent or r["day"]!=file.stem or set(r["accounts"])!=set(LIVE)
                or digest({k:v for k,v in r.items() if k!="proof"})!=r["proof"]):
            raise ValueError("Изменён журнал H6")
        parent = r["proof"]
        records.append(r)
    return plan,records


def add_index(index,d,offline=False):
    archive = Archive(HOME/"iss",offline=offline)
    batch = rows(archive.get(ROUTE,interval=24,**{"from":d,"till":d}),"candles")
    if (len(batch)!=1 or batch[0]["begin"][:10]!=d
            or not 0<batch[0]["low"]<=batch[0]["close"]<=batch[0]["high"]):
        raise ValueError("Нужна проверка IMOEX "+d)
    index[d] = batch[0]["close"]
    return archive.requests[0]["proof"]


def tape(records,samples,index):
    """Одинаковые закрытые дни по семи акциям. По будущим часам решений нет."""
    data = daily_data()
    past = data["dates"][-420:]
    series = {s:{d:data["series"][s][d] for d in past} for s in NAMES}
    segments = {s:{d:data["segments"][s][d] for d in past} for s in NAMES}
    old = h3.pa_hours.prepare(h3.source())
    if old["key"]!=h3.HOURS:
        raise ValueError("Другой архив H3")
    seed = {s:old["data"]["symbols"][s]["rows"][-650:] for s in NAMES}
    main = []
    benchmark = dict(zip(past,data["benchmark"][-len(past):],strict=True))
    terms, hours = {}, {}
    for row in records:
        d = row["day"]
        sample = samples[d]
        if row["main"]:
            if not row["index"] or not index.get(d):
                raise ValueError("Нужны оба индекса "+d)
            benchmark[d] = row["index"]
            main.append(d)
        for s in NAMES:
            fresh = list(h3.hourly(sample["data"][s]["minutes"]))
            seed[s].extend(fresh)
            if not row["main"]:
                continue
            daily = row["items"][s]["bar"]
            last = next(reversed(series[s]))
            card = sample["cards"][s]
            current = (int(card["LOTSIZE"]),float(card["MINSTEP"]))
            if (abs(daily[0]/series[s][last][3]-1)>.35 or current!=terms.get((s,last),current)):
                raise ValueError("Проверьте масштаб, лот и шаг "+s+d)
            terms[s,d] = current
            series[s][d] = daily
            segments[s][d] = segments[s][last]
            hours[s,d] = [(r[0][11:16],r[1],r[2],r[3],int(r[5])) for r in fresh
                          if "10:00"<=r[0][11:16]<"18:00"]
            if not hours[s,d]:
                raise ValueError("Проверьте часы основной сессии "+s+d)
    calendar = past+main
    picks = decisions(series,segments,calendar,benchmark,defaultdict(set),lambda s,d:d in main)
    streams,signals = defaultdict(dict),defaultdict(list)
    if not main:
        return main,streams,signals
    cutoff = (date.fromisoformat(records[-1]["day"])+timedelta(days=1)).isoformat()
    for s in NAMES:
        levels = next(h3.frames(seed[s],(8,),cutoff))[1]
        confirmed = h3.organize(levels,main,lambda d:"18:00")
        bars = candles((d,*series[s][d][:4]) for d in calendar)
        info = {q.day:q for q in snapshots(bars,set())}
        for j,d in enumerate(main,len(past)):
            day = series[s][d]
            pivot = info[d]
            changes = [[side,tag,f.known,float(f.level),float(f.previous)] for side in (1,-1)
                       for tag,f in confirmed[d,side] if f.previous]
            item = picks.get(d,{}).get(s,{})
            streams[s][d] = dict(bars=hours[s,d],close=day[3],high=day[1],low=day[2],
                prior=series[s][calendar[j-1]][3],factor=1,pivots=changes,member=True,rights=0,
                borrow=.14*float(fraction(calendar[j-1],d)),
                exits=item.get("exits",[]),atr=float(pivot.atr),trend=pivot.trend,cover=17,
                market=log(index[d]/index[calendar[j-19]]))
            entry = label(item)
            if not entry:
                continue
            side,owner = entry
            x,features = context(series[s],calendar[:j+1],index,side,owner,pivot,s)
            lot,tick = terms[s,d]
            signals[d].append(dict(id=s+"/"+d,symbol=s,issuer=ISSUER.get(s,s),owner=owner,
                  day=d,side=side,levels=features,x=x,lot=lot,tick=tick,
                  short=float(item["short"]) if "short" in item else None,
                  previous=next((bar[4] for bar in hours[s,d] if bar[0]=="11:00"),0)))
    return main,streams,signals


def advance(main,streams,signals,index,eligible):
    """До первого своевременного сигнала все счета пусты."""
    orders,volumes = [],{}
    rejected = []
    for start,d in zip(main,main[1:]):
        if start not in eligible:
            continue
        for item in signals.get(start,()):
            if ((date.fromisoformat(d)-date.fromisoformat(start)).days>1
                    or item["side"]<0 and not allowed(d,"11:00")):
                if d==main[-1]:
                    rejected.append(item["id"])
                continue
            volumes[item["id"]] = item["previous"]
            orders.append(dict(item,start=d))
    output = {}
    for name in LIVE:
        a = account(orders,main,streams,index,volumes,name,ongoing=True,keep=True)
        opened = []
        for p in a["active"]:
            c,result = p["order"],p["result"]
            opened.append(dict(id=c["id"],entry=c["px"],qty=result["remaining"],side=c["side"],
                stop=result["last"],pending=result["pending"],net=result["net"],
                events=[x for x in result.get("events",[]) if x["stamp"][:10]==main[-1]]))
        output[name] = dict(nav=a["nav"],dd=a["dd"],accepted=a["accepted"],closed=a["closed"],
            positions=opened,expired=rejected,day=a["ledger"][-1] if main else None,
            entries=[e for e in a["decisions"] if e["day"]==main[-1]],
            exits=[t for t in a["trades"] if t["exit"][:10]==main[-1]])
    return output


def collect(folder=FOLDER):
    plan,old = journal(folder)
    previous,records = h2.journal()
    if (plan["h2"]!=digest(previous) or [r["source"] for r in old]!=
            [r["proof"] for r in records[:len(old)]]):
        raise ValueError("Не совпал первый журнал H2")
    samples = h3.snapshots(plan,records)
    index = inputs()["index"]
    sources = {}
    for i,r in enumerate(records):
        d = r["day"]
        sources[d] = add_index(index,d,offline=i<len(old)) if r["main"] else None
        if i<len(old) and old[i]["index_source"]!=sources[d]:
            raise ValueError("Изменился ранее записанный IMOEX")
    if not records:
        return status(folder)
    main,streams,signals = tape(records,samples,index)
    parent = digest(plan)
    timely = set()
    for i,r in enumerate(records):
        d = r["day"]
        if i<len(old):
            stamp = datetime.fromisoformat(old[i]["stamp"])
        else:
            stamp = now()
        state = h3.classify(plan,r,stamp)
        if state=="timely":
            timely.add(d)
        if i<len(old)-1:
            if state!=old[i]["status"]:
                raise ValueError("Изменился статус наблюдения")
            parent = old[i]["proof"]
            continue
        cal = [day for day in main if day<=d]
        values = advance(cal,streams,signals,index,timely)
        if i>=len(old):
            stamp = now()
            if h3.classify(plan,r,stamp)!=state:
                raise ValueError("Наступил крайний срок наблюдения")
        item = dict(parent=parent,stamp=stamp.isoformat(),day=d,status=state,source=r["proof"],
                    index_source=sources[d],imoex=index.get(d) if r["main"] else None,
                    signals=signals.get(d,[]) if state=="timely" else [],accounts=values)
        item["proof"] = digest(item)
        save(folder/(d+".json"),encode(item))
        parent = item["proof"]
    return status(folder)


def status(folder=FOLDER):
    if not (folder/"active.json").is_file():
        return dict(enabled=False)
    plan,data = journal(folder)
    return dict(enabled=True,created=plan["created"],after=plan["after"],through=data[-1]["day"] if data else None,
        timely=sum(r["status"]=="timely" for r in data),late=sum(r["status"]=="late" for r in data),
        signals=sum(len(r["signals"]) for r in data),accounts=data[-1]["accounts"] if data else {},
        proof=data[-1]["proof"] if data else digest(plan))


if __name__=="__main__":
    if "--enable" in sys.argv:
        enable()
    result = collect() if "--collect" in sys.argv else status()
    print({k:v for k,v in result.items() if k!="accounts"})
