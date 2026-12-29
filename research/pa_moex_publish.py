"""Сверка денежных потоков и выпуск PA-RU-1 из неизменяемых расчётов."""
from collections import Counter
from datetime import date
from decimal import Decimal as D
import hashlib
import json
import math
import zlib

import numpy as np

from backtesting.pa_moex import INTRADAY, LABELS
from market_data.moex_hours import hours
from market_data.snapshots import digest, encode
from research.m1 import csv_bytes, save
from research.pa_moex import DATES, HOME, HOURS, PROTOCOL, SOURCE, VERSION, file, grid
from research.price_action import HOME as PA1, totals
from web.routers.price_action import load
from web.routers.pa_moex import FILES, EXTRA, extra_table, render

STUDY = "09b738eb916170e8ea1e579fe246f2f60741a07a0dc58a781ab66560d4a8e7f5"


def by_zone(pa, records):
    rows = []
    for x in pa["observations"]:
        if not x["selected"] or not x["deadline"]:
            continue
        note = records[x["date"]][x["symbol"]]
        z = note["zone"] or {}
        if any(x[k]!=note[k] for k in ("pa","side","e")) or z and z["as_of"]>=x["e"]:
            raise ValueError("Несовпадение с PA-1")
        rows.append(dict(x, cluster=bool(z), low=z.get("low"), high=z.get("high"),
                         known=z.get("as_of"), anchors=z.get("pairs"), levels=z.get("levels")))
    if len(rows)!=745:
        raise ValueError("Изменились окна PA-1")
    matrix = []
    for pa_flag in (False, True):
        for zone in (False, True):
            cell = [r for r in rows if r["pa"]==pa_flag and r["cluster"]==zone]
            matrix.append(dict(pa=pa_flag, zone=zone, normal=totals(cell,"result"), equal=totals(cell,"equal")))
    return rows, matrix


def interval(curve, base):
    """Парная разность средних дневных изменений. У последнего блока свой вес."""
    if len(curve)<2 or len(curve)!=len(base):
        raise ValueError("Различные периоды")
    x, y = np.asarray(curve,dtype=float), np.asarray(base,dtype=float)
    if not np.all(np.isfinite([x,y])) or min(x.min(),y.min())<=0:
        raise ValueError("Некорректный капитал")
    delta = 25200*(np.diff(x)/x[:-1] - np.diff(y)/y[:-1])
    chunks = (delta[i:i+60] for i in range(0,len(delta),60))
    blocks = np.array([(seg.sum(),len(seg)) for seg in chunks])
    rng = np.random.default_rng(29122026)
    samples = blocks[rng.integers(0,len(blocks),size=(10000,len(blocks)))].sum(axis=1)
    lo, hi = np.quantile(samples[:,0]/samples[:,1], [.025,.975])
    return dict(mean=round(float(delta.mean()),4), low=round(float(lo),4), high=round(float(hi),4))


def trades(key, daily, last):
    """Независимое восстановление по источнику. Комиссия уже входит в amount."""
    log = {}
    for row in daily:
        for e in row["events"]:
            kind = e["kind"]
            if kind not in ("exit","entry","borrow","dividend"):
                continue
            source, side, s = e["source"], e["side"], e["symbol"]
            stamp = row["day"]+" "+e["time"]
            if kind=="entry" and source not in log:
                log[source] = dict(key=key, source=source, symbol=s, model=e["model"], side=side, entry=stamp,
                    last_fill=stamp, qty=0, remaining=0, reason="", fees=D(0), borrow=D(0),
                    dividend=D(0), cash=D(0), marked=D(0), pnl=D(0))
            item = log[source]
            amount = D(e["amount"])
            if kind=="borrow":
                item["borrow"] += amount
            elif kind=="dividend":
                item["dividend"] += side*amount
            else:
                item["cash"] += side*amount*(1 if kind=="exit" else -1)
                item["fees"] += D(e["fee"])
                item["remaining"] = e["held"]
                item["last_fill"] = stamp
                if kind=="entry":
                    item["qty"] += e["quantity"]
                else:
                    item["reason"] = e["reason"]
    for item in log.values():
        item["marked"] = item["side"]*item["remaining"]*D(str(last[item["symbol"]]))
        item["pnl"] = item["cash"]+item["dividend"]-item["borrow"]+item["marked"]
    for side, field in [(1,"long_net"),(-1,"short_net")]:
        if sum(x["pnl"] for x in log.values() if x["side"]==side)!=D(daily[-1][field]):
            raise ValueError("Сделки не сходятся со счётом "+key+" "+field)
    return list(log.values())


def sensitivity(log, result):
    amounts = [x["pnl"] for x in log if not x["remaining"]]
    profits = sorted((x for x in amounts if x>0), reverse=True)
    loss = -sum(x for x in amounts if x<0)
    count = min(len(profits),math.ceil(.1*len(amounts)))
    without = result["net_pct"]-float(sum(profits[:count]))/1000
    return dict(completed=len(amounts), profitable=len(profits), top_count=count,
                pf=round(float(sum(profits)/loss),3) if loss else None,
                without_top_pct=round(without,4), open_positions=len(log)-len(amounts),
                pa_pnl=round(float(sum(x["pnl"] for x in log if x["model"]=="pa_turn")),2))


def watch(alerts):
    ready, counts = {}, Counter()
    for x in alerts:
        day, stamp = x["known"][:10],x["known"][11:16]
        if day < DATES["all"][0]:
            continue
        tf = str(x["size"])+"H"
        counts[tf] += 1
        h = hours(day,primary=True)
        if h and h.contains(stamp):
            counts[tf+"_main"] += 1
            k = (x["symbol"], day, tf, x["side"])
            if k not in ready or ready[k]>x["known"]:
                ready[k] = x["known"]
    return ready, {tf:dict(seen=counts[tf], eligible=counts[tf+"_main"]) for tf in INTRADAY}


def details(t, raw, ready):
    orders = {(r["day"],e["symbol"]):e for r in raw["days"] for e in r["events"] if e["kind"]=="order"}
    entered = {(r["day"],e["symbol"]) for r in raw["days"] for e in r["events"] if e["kind"]=="entry"}
    attempts, exits = [], []
    for o in raw["orders"]:
        k = (o["day"],o["symbol"])
        attempts.append(dict(key=t.key, **o, filled=k in entered, reason=orders[k]["reason"]))
    seen = {}
    for e in raw["early"]:
        if t.version in INTRADAY:
            k = (e["symbol"],e["day"],t.version,-e["side"])
            if e["source"] not in seen:
                seen[e["source"]] = ready[k]
            signal = seen[e["source"]]
            if signal>e["day"]+" "+e["time"]+":00":
                raise ValueError("Преждевременный выход")
        else:
            signal = e["signal"]
            if signal>=e["day"]:
                raise ValueError("Сигнал из будущего")
        exits.append({**e,"signal":signal,"key":t.key})
    return attempts, exits


def build():
    registration = (HOME/"registration").read_text(encoding="ascii")
    if len(registration)!=64 or not all(c in "0123456789abcdef" for c in registration):
        raise ValueError("Регистрация не найдена")
    folder = HOME/registration
    study = json.loads((folder/"study.json").read_bytes())
    if digest(study)!=STUDY or study["registration"]!=registration or study["failed"]:
        raise ValueError("Неподтверждённый расчёт")
    pa, pa_key = load(PA1)
    rows, matrix = by_zone(pa,study["records"])
    ready, sizes = watch(study["alerts"])
    tables = {"zones.csv":rows,"conditions.csv":[],"exits.csv":[],"trades.csv":[],
              "daily.csv":[],"hours.csv":study["quality"],"alerts.csv":study["alerts"]}
    prices = {s:{x[0]:x[-1] for x in history} for s,history in pa["results"].items()}
    results, dates, curves, controls = {}, {}, {}, {}
    for t in grid():
        r = study["results"][t.key]
        ref = study["results"][t.reference]
        raw = json.loads(zlib.decompress(file(folder,t).read_bytes()))
        if digest(raw)!=r["proof"]:
            raise ValueError("Не совпал счёт "+t.key)
        daily = raw["days"]
        labels = [d["day"] for d in daily]
        if dates.setdefault(t.period,labels)!=labels:
            raise ValueError("Различаются даты стратегий")
        values = [float(d["equity"]) for d in daily]
        if t.version=="base":
            controls[t.key] = values
        ci = interval(values,controls[t.reference])
        last = {s:by_date[labels[-1]] for s,by_date in prices.items()}
        log = trades(t.key,daily,last)
        attempts, exits = details(t,raw,ready)
        if len(log)!=r["buys"]+r["opened"] or len({x["source"] for x in exits})!=r["early"]:
            raise ValueError("Разошлось количество сделок "+t.key)
        stats = sensitivity(log,r)
        delta = round(r["net_pct"]-ref["net_pct"],6)
        dd = round(r["drawdown_pct"]-ref["drawdown_pct"],6)
        stress = {f"net_{bp}bp":round(r["net_pct"]-r["turnover"]*bp/10000000,5) for bp in (5,10,20)}
        years = (date.fromisoformat(labels[-1])-date.fromisoformat(labels[0])).days/365.2425
        stats.update(cagr=round(100*((values[-1]/values[0])**(1/years)-1),4),
                     delta=delta, dd_delta=dd, **stress, annual=ci["mean"], ci_low=ci["low"], ci_high=ci["high"])
        results[t.key] = dict(r,control=r.get("control"), **stats)
        if t.case=="base":
            # В интерфейсе достаточно точек раз в неделю. Экспорт хранит каждую дату.
            curves[t.key] = [*values[:-1:5],values[-1]]
            tables["daily.csv"].extend(dict(key=t.key,day=d["day"],equity=d["equity"],
                long_net=d["long_net"],short_net=d["short_net"],monthly=d["monthly"]) for d in daily)
            tables["trades.csv"].extend(log)
            tables["conditions.csv"].extend(attempts)
            tables["exits.csv"].extend(exits)
    tables["summary.csv"] = list(results.values())
    if set(tables)!=set(FILES):
        raise ValueError("Неполный выпуск")
    check = [r for r in results.values() if r["model"]=="fib_exit" and r["side"]=="both" and
             r["leverage"]==1 and (r["period"] in ("A","B") or r["scenario"].startswith("no-"))]
    passed = all(r["delta"]>0 and r["dd_delta"]<=0 and (r["period"]=="all" or r["ci_low"]>0) for r in check)
    if len(check)!=18:
        raise ValueError("Не все сравнения с контролем")
    out = {name:csv_bytes(data) for name,data in tables.items()}
    report = dict(version=VERSION, source=SOURCE, registration=registration, study=STUDY,
        hours=HOURS, protocol=PROTOCOL, pa=pa_key, through=pa["through"], results=results, matrix=matrix,
        passed=passed, admission=False, labels=list(LABELS.items()), bars=sizes, dates=DATES, curves=curves,
        timeline={p:[*d[:-1:5],d[-1]] for p,d in dates.items()},
        files={name:hashlib.sha256(buf).hexdigest() for name,buf in out.items()})
    return report,out


def publish():
    report,tables = build()
    key = digest(report)
    folder = HOME/key
    folder.mkdir(parents=True,exist_ok=True)
    for name,buf in tables.items():
        save(folder/name,buf)
    save(folder/"report.json",encode(report))
    for name in EXTRA:
        save(folder/name,extra_table(HOME,name).read_bytes())
    html = render(json.loads((folder/"report.json").read_bytes()),offline=True)
    out = folder/digest(html)
    out.mkdir(exist_ok=True)
    save(out/"index.html",html.encode())
    save(HOME/"published",key.encode())
    print(out/"index.html")


if __name__=="__main__":
    publish()
