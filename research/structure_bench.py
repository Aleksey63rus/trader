"""H8. Сопоставимые ориентиры на датах и тарифах исторического опыта H7."""
from datetime import date
from decimal import Decimal as D
from html.parser import HTMLParser
import hashlib
import json
import sys
import urllib.request

from market_data.snapshots import ROOT, digest, encode, now
from research.m1 import save

HOME = ROOT / "data/research/structure_20261230"
URL_INDEX = ("https://iss.moex.com/iss/engines/stock/markets/index/boards/SNDX/"
             "securities/MCFTR/candles.json?from=2017-02-01&till=2026-12-25"
             "&interval=24&iss.meta=off&start=")
URL_CBR = ("https://www.cbr.ru/hd_base/ruonia/dynamic/?UniDbQuery.Posted=True"
           "&UniDbQuery.From=01.01.2017&UniDbQuery.To=25.12.2026&UniDbQuery2.Posted=True"
           "&UniDbQuery2.From=01.01.2017&UniDbQuery2.To=25.12.2026&UniDbQuery2.I1=1")


def snapshot(name,url,fetch):
    """Запросы разрешены лишь при первичном заполнении. Повтор читает исходные страницы."""
    folder = HOME/"bench_sources"
    path = folder/name
    meta = folder/(name+".json")
    if fetch and not path.exists():
        folder.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(url,timeout=35) as reply:
            body = reply.read()
            if reply.status!=200 or reply.url!=url:
                raise ValueError("Изменился адрес источника "+url)
        entry = dict(url=url,sha256=hashlib.sha256(body).hexdigest(),observed=now().isoformat())
        save(path,body)
        save(meta,encode(entry))
    body = path.read_bytes()
    entry = json.loads(meta.read_bytes())
    if entry["url"]!=url or hashlib.sha256(body).hexdigest()!=entry["sha256"]:
        raise ValueError("Подмена ответа "+name)
    return body

class IndexSeries(HTMLParser):
    """Числовой ряд ЦБ. Другие таблицы и данные скриптов не учитываем."""
    def __init__(self):
        super().__init__()
        self.inside = self.in_cell = False
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag=="table":
            self.inside = dict(attrs).get("class")=="data"
        if not self.inside:
            return
        if tag=="tr":
            self.row = []
        if tag in ("th","td"):
            self.in_cell = True
            self.cell = ""

    def handle_data(self, s):
        if self.in_cell:
            self.cell += s

    def handle_endtag(self, tag):
        if not self.inside:
            return
        if tag in ("th","td"):
            self.in_cell = False
            self.row.append(self.cell.strip())
        if tag=="tr":
            self.rows.append(self.row)
        if tag=="table":
            self.inside = False


def ruonia(body):
    parser = IndexSeries()
    parser.feed(body.decode("utf8"))
    if not parser.rows or parser.rows[0]!=["Дата","Индекс"]:
        raise ValueError("Неверный заголовок ЦБ")
    out = {}
    prev = None
    for label,raw in parser.rows[1:]:
        dd,mm,yyyy = map(int,label.split("."))
        day = date(yyyy,mm,dd)
        v = D(raw.replace(",","."))
        if (prev and (prev-day).days!=1) or not v.is_finite() or v<=0:
            raise ValueError("Разрыв в данных RUONIA")
        out[day.isoformat()] = v
        prev = day
    if min(out)!="2017-01-01" or max(out)!="2026-12-25":
        raise ValueError("Границы RUONIA")
    return out


def increments(dates,levels):
    """Только оценка прошедшего интервала на известный остаток, без сигнала на вход."""
    if dates!=sorted(set(dates)):
        raise ValueError("Календарь")
    return {d:float(levels[d]/levels[dates[i-1]]-1) if i else 0. for i,d in enumerate(dates)}


def mcftr(fetch):
    levels = {}
    for start in range(0,2500,500):
        payload = json.loads(snapshot(f"mcftr{start}.txt",URL_INDEX+str(start),fetch))
        page = payload["candles"]
        if page["columns"]!=["open","close","high","low","value","volume","begin","end"]:
            raise ValueError("Не совпали поля MCFTR")
        if len(page["data"])!=(500 if start<2000 else 489):
            raise ValueError("Объём выдачи MCFTR")
        for op,cl,hi,lo,_,_,a,b in page["data"]:
            d = a[:10]
            if (not 0<lo<=min(op,cl)<=max(op,cl)<=hi or d in levels or b[:10]!=d or
                    levels and d<=next(reversed(levels)) or not "2017-02-01"<=d<="2026-12-25"):
                raise ValueError("Дата или уровень MCFTR")
            levels[d] = cl
    return levels

MC_KEY = "244f84f92d3d055cfee69466ea0a63678420f28a7ce14023602d75398d20f6ab"
CBR_KEY = "a99f59c43ecc72234f300d839ee909840c9605db8066fd3af2a5eef236e677e8"
RATES = "8119c428756e306a16e81e15859cda8e260d3330c9446f94735557f18520edd1"
PROOF = "57ed11bacdaf21c83f5b5bb61e4ef134ba53cc0c94bcdd465be9157500eab6f7"
CAPITAL = D(100000)
LABELS = {"basket":"Купить и держать · 7 акций", "sber":"Купить и держать · SBER",
          "gazp":"Купить и держать · GAZP", "imoex":"Индекс IMOEX",
          "mcftr":"Полная доходность MCFTR", "ruonia":"Индекс RUONIA"}


def external(dates,fetch=False):
    from research.management_data import inputs
    imoex = inputs()["index"]
    cbr = ruonia(snapshot("ruonia.html",URL_CBR,fetch))
    mc = mcftr(fetch)
    rates = increments(dates,cbr)
    if (digest(rates)!=RATES or digest({k:str(v) for k,v in cbr.items()})!=CBR_KEY
            or digest(mc)!=MC_KEY or set(dates)-set(imoex)
            or set(dates)-set(mc)!={"2022-03-24"} or set(mc)-set(dates)):
        raise ValueError("Изменилась версия индексов H8")
    return dict(imoex=imoex,mcftr=mc,ruonia=cbr),rates


def score(curve):
    if not curve or min(curve)<=0:
        raise ValueError("Капитал")
    peak = float(CAPITAL)
    dd = 0.
    for v in curve:
        peak = max(peak,v)
        dd = max(dd,1-v/peak)
    return dict(nav=curve[-1],pct=round(100*(curve[-1]/float(CAPITAL)-1),5),dd=round(100*dd,5))


def normalized(dates,levels,gaps):
    """База индекса — первое закрытие. Пропуск оставляет прежнюю оценку только в графике."""
    curve = []
    first = levels[dates[0]]
    for day in dates:
        if day in gaps and day not in levels and curve:
            curve.append(curve[-1])
        else:
            curve.append(round(float(CAPITAL*D(str(levels[day]))/D(str(first))),2))
    return curve


def paydays(dates,events):
    from bisect import bisect_left
    mapped = {}
    seen = set()
    for item in events:
        s,d = item["symbol"],item["ex"]
        # LKOH и NLMK объявляли разные выплаты на один день реестра.
        key = s,item["record"],D(item["amount"])
        if key in seen or item["last"]>=d or key[-1]<=0:
            raise ValueError("Проверить корпоративное событие "+s+d)
        seen.add(key)
        if not dates[0]<=d<=dates[-1]:
            continue
        i = bisect_left(dates,d)
        if i and dates[i-1]!=item["last"]:
            raise ValueError("Не сходится последний день с правом "+s+d)
        mapped.setdefault((s,dates[i]),[]).append(item)
    return mapped


def archive(dates):
    from research.exit_data import inputs, NAMES
    from research.exit_scale import factor
    from research.fractal_study import source, HOURS
    from research import pa_hours, pa_intraday_check

    data = inputs()
    src = source()
    original,main,events = src[:3]
    if main!=data["dates"] or dates!=[d for d in main if d>="2017-02-01"]:
        raise ValueError("Другой календарь")
    h = pa_hours.prepare(src)
    if h["key"]!=HOURS:
        raise ValueError("Другой архив семёрки")
    pa_intraday_check.repair(h,src)
    bars = {}
    marks = {}
    for symbol in NAMES:
        if any(factor(symbol,d)!=1 for d in dates):
            raise ValueError("Изменился масштаб семёрки. Нужен пересчёт количества "+symbol)
        by_day = {q["date"]:q for q in original[symbol] if q["valid"]}
        for d in dates:
            o,hig,lo,cl,v,_ = data["series"][symbol][d]
            if not 0<lo<=min(o,cl)<=max(o,cl)<=hig or not v>0 or cl!=by_day[d]["close"]:
                raise ValueError("Дневная цена "+symbol+d)
            marks[symbol,d] = D(str(cl))
        for ts,op,hi,low,cl,volume in h["data"]["symbols"][symbol]["rows"]:
            key = symbol,ts[:10],ts[11:16]
            if key[2] not in ("10:00","11:00","16:00"):
                continue
            if (key in bars or not 0<low<=min(op,cl)<=max(op,cl)<=hi
                    or not volume>0 or volume!=int(volume)):
                raise ValueError("Часовая цена "+symbol+ts)
            bars[key] = (key[2],op,hi,low,int(volume))
    prev = dict(zip(main[1:],main))
    return marks,bars,prev,paydays(dates,events)


def enter(ticker,dates,budget,bars,prev,tariff):
    """Пока доля свободна, попытка каждый день. Размер задаётся до 11Ч по прежним данным."""
    from market_data.m5_terms import conditions
    from risk.shorts import policy
    from backtesting.continuity import slice_order
    for d in dates[:-1]:
        lot,tick = conditions(ticker,d)
        prior = bars[ticker,prev[d],"11:00"][4]
        reference = D(str(bars[ticker,d,"10:00"][1]))
        limit = reference*D("1.01")
        requested = min(int(budget/(limit*D("1.004"))),prior//10)//lot*lot
        if not requested:
            continue
        fill = slice_order(bars[ticker,d,"11:00"],requested,lot,tick,policy(tariff,True),True,limit)
        if not fill or not reference*D(".99")<=fill["price"]<=limit:
            continue
        if fill["quantity"]*fill["price"]+fill["fee"]>budget:
            raise ValueError("Исчерпана доля "+ticker)
        return d,lot,fill
    raise ValueError("Не исполнилась покупка "+ticker)


def hold(symbols,dates,tariff,source):
    from backtesting.continuity import slice_order
    from market_data.m5_terms import conditions
    from research.short_plan import COSTS
    from risk.shorts import policy
    if not symbols or len(set(symbols))!=len(symbols):
        raise ValueError("Повтор бумаги")
    marks,bars,prev,events = source
    flat = D(COSTS[tariff][2])
    per = (CAPITAL-flat)/len(symbols)
    trades,rights,active = [],[],set()
    nav = [CAPITAL]*len(dates)
    gross = commission = spent = D(0)
    for s in symbols:
        entry,lot,buy = enter(s,dates,per,bars,prev,tariff)
        qty = buy["quantity"]
        out_lot,tick = conditions(s,dates[-1])
        if qty%out_lot:
            raise ValueError("Остаток неполного лота "+s)
        sell = slice_order(bars[s,dates[-1],"16:00"],qty,out_lot,tick,policy(tariff,False),False)
        if not sell or sell["quantity"]!=qty:
            raise ValueError("Неполное закрытие при расчёте "+s+dates[-1])
        active.update((entry,dates[-1]))
        commission += buy["fee"]+sell["fee"]
        cost = qty*buy["price"]+buy["fee"]
        spent += cost
        dividends = D(0)
        for i,d in enumerate(dates):
            if d<entry:
                continue
            if d>entry:
                for item in events.get((s,d),()):
                    amount = D(item["amount"])*qty
                    dividends += amount
                    rights.append(dict(symbol=s,qty=qty,day=d,ex=item["ex"],last=item["last"],
                        amount=float(amount),per_share=float(item["amount"]),record=item["record"]))
            value = sell["price"]*qty-sell["fee"] if d==dates[-1] else marks[s,d]*qty
            nav[i] += value+dividends-cost
        gross += dividends
        net = sell["price"]*qty-sell["fee"]+dividends-cost
        trades.append(dict(symbol=s,entry=entry,exit=dates[-1],attempts=dates.index(entry)+1,
            lot=lot,exit_lot=out_lot,qty=qty,price=float(buy["price"]),end=float(sell["price"]),
            fee=float(buy["fee"]+sell["fee"]),rights=float(dividends),net=float(net)))
    months = set()
    curve = []
    for d,v in zip(dates,nav,strict=True):
        if d in active:
            months.add(d[:7])
        curve.append(round(float(v-flat*len(months)),2))
    monthly = flat*len(months)
    if abs(sum(t["net"] for t in trades)+float(CAPITAL-monthly)-curve[-1])>.006:
        raise ValueError("Не сходится контрольная сумма счёта")
    result = dict(score(curve),n=len(trades),fee=float(commission),monthly=float(monthly),
                  rights=round(float(gross),4),used=round(float(spent/CAPITAL*100),5))
    return result,curve,trades,rights


def run(fetch=False):
    from research.selection_report import load, STUDY
    from research.exit_data import NAMES
    windows = load()["dates"]
    levels,rates = external(windows["all"],fetch)
    source = archive(windows["all"])
    missing = {"mcftr":["2022-03-24"]}
    baskets = dict(basket=NAMES,sber=("SBER",),gazp=("GAZP",))
    accounts,curves,trades,rights = {},{},{},[]
    for name,dates in windows.items():
        for tariff in ("investor","trader"):
            for k in LABELS:
                key = "/".join((name,tariff,k))
                if k in baskets:
                    a,c,t,r = hold(baskets[k],dates,tariff,source)
                    trades[key] = t
                    rights.extend(dict(account=key,**q) for q in r)
                else:
                    c = normalized(dates,levels[k],missing.get(k,()))
                    a = dict(score(c),n=0,fee=0.,monthly=0.,rights=0.,used=100.)
                accounts[key] = a
                curves[key] = c
    book = [dict(account=key,**trade) for key,items in trades.items() for trade in items]
    body = dict(labels=LABELS,accounts=accounts,curves=curves,dates=windows,rates=rates,missing=missing,
                trades=book,rights=rights,source=STUDY,mcftr=MC_KEY,ruonia=CBR_KEY)
    body["proof"] = digest(body)
    if body["proof"]!=PROOF:
        raise ValueError("Итог ориентиров H8 отличается от зарегистрированного")
    save(HOME/"rates.json",encode(rates))
    save(HOME/"bench.json",encode(body))
    print(body["proof"],len(accounts),len(book),len(rights))
    return body


def load():
    doc = json.loads((HOME/"bench.json").read_bytes())
    if doc.get("proof")!=PROOF or digest({k:v for k,v in doc.items() if k!="proof"})!=PROOF:
        raise ValueError("Изменение результатов ориентиров H8")
    return doc


if __name__=="__main__":
    run("--fetch" in sys.argv)
