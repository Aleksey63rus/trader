"""Независимая сверка дневных журналов, целей и денежных итогов H5."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.pilot_metrics import plain
from backtesting.protect import RULES, REF, RETURN, RELAY, TAKE, RETRY
from market_data.snapshots import digest, encode
from research import protect_study as study, protect_wide as panel
from research.exit_moves import Minutes, summary
from research.m1 import save
from research.pa_moex_publish import trades, sensitivity, interval
from research.protect_study import HOME, PROTOCOL, NAMES
from research.target_report import enrich
from risk.sizing import grid

PROOFS = {
    "wide":"c7358974a00a9b725d0b793495da0a92ff3e61eaa5bbba53ce5a9402c0741150",
    "bridge":"df3abf444d1e3856715cd2e2e65423ee3482db63d965170221e6b669122c9fbd",
    "minute":"25952662474d0942994b6e3e9ccd439b7705135452cc093d6f9a80e700079264",
    "locked":"701d8ebfae1e35dc6bf63f391b6121f2d8bb06d4b7fd96025027c42d24aa7926",
}


def read(mode):
    if mode=="minute":
        path = HOME/digest(study.config())/"study.json"
    else:
        path = HOME/(mode+".json")
    data = json.loads(path.read_bytes())
    if digest(data)!=PROOFS[mode]:
        raise ValueError("Несовпадение серии "+mode)
    if mode!="locked":
        root = HOME/data.get("registration",data.get("root"))
        if digest(json.loads((root/"registration.json").read_bytes()))!=root.name or data.get("failed"):
            raise ValueError("Неверная регистрация")
    return data


def audit(t,raw,checks,v=None,tape=None):
    fills,logs = defaultdict(list),defaultdict(list)
    parents = {}
    for row in raw["days"]:
        for e in row["events"]:
            if e["kind"] in ("entry","exit"):
                fills[e["source"]].append(dict(day=row["day"],**e))
    for e in raw["log"]:
        logs[e["source"]].append(e)
    for src,events in fills.items():
        entries = [x for x in events if x["kind"]=="entry"]
        first,end = entries[0],entries[-1]
        s,side = first["symbol"],first["side"]
        start = end["day"]+" "+end["time"]
        qty = sum(x["quantity"] for x in entries)
        avg = sum(D(x["price"])*x["quantity"] for x in entries)/qty
        sl = D(first["stop"])
        arm = target = hit = None
        for e in logs[src]:
            kind = e["kind"]
            stamp = e["day"]+" "+(e["time"] or "24:00")
            if kind=="arm":
                if (arm or t.version not in RELAY|set(RETURN) or stamp<=start or
                        D(e["entry"])!=avg or (D(e["best"])-avg)*side<D(e["risk"])):
                    raise ValueError("Активация раньше 1R")
                arm = stamp
                checks["armed"]+=1
            elif kind=="move":
                level = D(e["stop"])
                if stamp<=start or (level-sl)*side<=0:
                    raise ValueError("Ослабление защиты "+src)
                if "frame" in e:
                    if (not start<e["known"]<=stamp or e["frame"]!=8 or not e["previous"] or
                            t.version in RELAY and (not arm or arm>=e["known"])):
                        raise ValueError("Преждевременный фрактал")
                    px = min(D(e["level"])*side,D(e["previous"])*side)*side
                    tick = D(e["tick"])
                    if level!=grid(px,tick,up=side<0)-side*tick:
                        raise ValueError("Не совпал выбор фрактала")
                    checks["fractals"]+=1
                elif t.version in RELAY or t.version in RETURN:
                    if not arm or stamp<arm:
                        raise ValueError("Нет активации")
                    if v is not None:
                        from market_data.m5_terms import conditions
                        tick = conditions(s,e["day"])[1]
                        pct = RETURN.get(t.version,30 if t.version in ("combo","union") else 100)
                        value = avg+(D(e["best"])-avg)*(100-pct)/100
                        if level!=grid(value,tick,up=side<0):
                            raise ValueError("Неверная доля")
                sl = level
                checks["moves"]+=1
            elif kind=="plan":
                if t.version not in TAKE or hit or e["asof"]>e["day"] or e["time"] and e["asof"]>=e["day"]:
                    raise ValueError("Дата пересмотра TP")
                target = None
                if e["levels"]:
                    price,volume = e["levels"][0]
                    target = D(price)
                    entry = D(e["entry"])
                    mult = 3+side*e["trend"]
                    dist = max(D(e["risk"]),mult*D(e["atr"]))
                    if e["cap"] is not None:
                        dist = (D(e["cap"])-entry)*side
                        if not D(e["risk"])<=dist<mult*D(e["atr"]):
                            raise ValueError("Преграда вне цели")
                        checks["limited"]+=1
                    if (mult!=e["multiple"] or volume!=e["qty"] or
                            target!=grid(entry+side*dist,D(e["tick"]),up=side>0) or
                            e["close"] and (target-D(e["close"]))*side<=0):
                        raise ValueError("Пересчёт цели")
                    if v is not None:
                        snap = v.context[s,e["asof"]]
                        levels = snap.ceilings if side>0 else snap.floors
                        near = min(((px-entry)*side for px in levels if (px-entry)*side>=D(e["risk"])),default=None)
                        if (snap.atr!=D(e["atr"]) or snap.trend!=e["trend"] or
                                near is not None and near<dist or e["cap"] is not None and near!=dist):
                            raise ValueError("Признаки цели")
                checks["plans"]+=1
                checks["revisions"]+=int(not e["time"])
            elif kind=="target":
                if not target or hit or stamp<=start or target!=D(str(e["price"])) or qty!=e["qty"]:
                    raise ValueError("Касание без цели")
                if tape is not None:
                    bar, = (r for r in tape.rows(s,e["day"]) if r[0]==e["time"])
                    if ((D(str(bar[2 if side>0 else 3]))-target)*side<0 or
                            (D(str(bar[3 if side>0 else 2]))-sl)*side<=0):
                        raise ValueError("Сначала сработал стоп")
                hit = stamp
                checks["hits"]+=1
            elif kind=="retry":
                last = events[-1]
                if (last["reason"]!="Защита" or last["held"] or side!=1 or last["day"]!=e["origin"]
                        or first["model"] not in ("average","channel") or t.version not in RETRY):
                    raise ValueError("Источник повтора")
                if e["candidate"]:
                    pa,fr = e["pa"],e["fractal"]
                    rule = t.version
                    if (not 1<=e["elapsed"]<=5 or D(e["close"])<=D(e["edge"]) or
                            any(x and not e["origin"]<x[:10]<=e["day"] for x in (pa,fr)) or
                            rule in ("repa","both") and not pa or rule in ("refrac","both") and not fr or
                            rule in ("union","either") and not (pa or fr) or e["candidate"] in parents):
                        raise ValueError("Подтверждение повтора")
                    if v is not None and (v.number[e["day"]]-v.number[e["origin"]]!=e["elapsed"] or
                            D(str(v.rows[s][e["origin"]]["high"]))!=D(e["edge"]) or
                            pa and not (v.context[s,pa].pa or "")>e["origin"] or
                            fr and not any(x.known==fr and x.center[:10]>e["origin"]
                            for d in sorted(v.main) if e["origin"]<d<=e["day"] for _,x in v.levels[s,8].get((d,1),()))):
                        raise ValueError("Повтор не подтверждён исходными данными")
                    parents[e["candidate"]]=src
                    checks["orders"]+=1
            else:
                raise ValueError("Неизвестное событие "+kind)
        for e in events:
            if e["reason"]=="Тейк-профит":
                if not hit or e["day"]+" "+e["time"]<=hit:
                    raise ValueError("Нет задержки исполнения")
                checks["target_fills"]+=1
    if set(parents)&set(parents.values()) or set(logs)-set(fills):
        raise ValueError("Цепочка повторов или неизвестная позиция")
    return fills,logs,parents


def gate(results,mode,m):
    subset = [x for x in results.values() if x["model"]==m and x["side"]=="both"]
    main = [x for x in subset if x["period"] in ("A","B")]
    stress = [x for x in subset if x["scenario"].startswith("no-") or x["scenario"]=="matched"]
    needed = {"minute":14,"wide":2,"bridge":0}[mode]
    if len(main)!=4 or len(stress)!=needed:
        raise ValueError("Неполный набор испытаний")
    return dict(gain=sum(x["delta"]>0 for x in main),risk=sum(x["change_dd"]<=0 for x in main),
                interval=sum(x["ci_low"]>0 for x in main),stress=sum(x["delta"]>0 for x in stress),
                total=len(stress),passed=all(x["delta"]>0 and x["change_dd"]<=0 and x["ci_low"]>0
                for x in main) and all(x["delta"]>0 for x in stress))


def hourly_rows(positions,fills,logs,parents):
    for x in positions:
        events = fills[x["source"]]
        def average(kind):
            parts = [q for q in events if q["kind"]==kind]
            volume = sum(q["quantity"] for q in parts)
            if volume:
                return round(sum(q["quantity"]*float(q["price"]) for q in parts)/volume,8)
        yield dict(key=x["key"],symbol=x["symbol"],model=x["model"],source=x["source"],
                   side=x["side"],start=x["entry"],end=x["last_fill"] if not x["remaining"] else None,
                   entry=average("entry"),exit=average("exit"),quantity=x["qty"],remaining=x["remaining"],
                   net=float(x["pnl"]),fees=float(x["fees"]),borrow=float(x["borrow"]),rights=float(x["dividend"]),
                   reason=x["reason"] if not x["remaining"] else "Открыта",log=logs[x["source"]],
                   parent=parents.get(x["source"]),fills=[{k:e[k] for k in ("day","time","kind","price",
                       "quantity","fee","stop","reason")} for e in events])


def build(mode):
    data = read(mode)
    is_main = mode=="minute"
    root = HOME/data.get("registration",data.get("root"))
    results = data["results"]
    curves,books,stats,series = {},{},{},{}
    checks = Counter()
    v = study.prepare() if is_main else None
    trials = list(study.grid() if is_main else panel.grid(mode=="bridge"))
    if set(results)!={t.key for t in trials}:
        raise ValueError("Другой набор счетов")
    with ExitStack() as stack:
        tape = Tape(stack) if is_main else None
        if v:
            calendar = sorted(v.main)
            measure = Minutes(tape,calendar)
        for i,t in enumerate(trials):
            key = t.key
            report = results[key]
            path = study.file(root,t) if is_main else root/(digest(key)+".z")
            raw = json.loads(zlib.decompress(path.read_bytes()))
            days = raw["days"]
            if digest(raw)!=report["proof"] or digest(days)!=report["daily_proof"]:
                raise ValueError("Счёт изменён "+key)
            fills,logs,parents = audit(t,raw,checks,v,tape)
            if is_main:
                positions = trades(key,days,{s:v.rows[s][days[-1]["day"]]["close"] for s in NAMES})
                report.update(sensitivity(positions,report))
            else:
                positions = raw["book"]
            if sum((D(str(x["pnl"])) for x in positions),D(0))-D(days[-1]["monthly"])!=D(days[-1]["equity"])-100000:
                raise ValueError("Денежный итог "+key)
            ref = replace(t,version=REF[t.version]).key
            curve = series[key] = [float(x["equity"]) for x in days]
            band = interval(curve,series[ref])
            report.update(reference=ref,delta=round(report["net_pct"]-results[ref]["net_pct"],6),
                          change_dd=round(report["drawdown_pct"]-results[ref]["drawdown_pct"],6),
                          ci_low=band["low"],ci_high=band["high"])
            if t.period=="all" and t.case=="base" and t.side=="both":
                curves[key] = [[r["day"],float(r["equity"])] for r in days]
                if is_main:
                    rows = measure.all(positions,days)
                    enrich(key,rows,fills,logs,parents,calendar,v,tape)
                    if len(rows)!=len(positions):
                        raise ValueError("Открытый остаток")
                else:
                    rows = list(hourly_rows(positions,fills,logs,parents))
                books[key] = rows
                retried = [x for x in rows if x["parent"] and x["end"]]
                events = raw["log"]
                stats[key] = dict(summary(rows) if is_main else {},requests=len(parents),returned=len(retried),
                    positive_retries=sum(x["net"]>0 for x in retried),
                    retry_net=round(sum(x["net"] for x in retried),2),
                    reached=sum(e["kind"]=="arm" for e in events),fractals=sum("frame" in e for e in events),
                    triggered=sum(e["kind"]=="target" for e in events),
                    target_exits=sum(x["reason"]=="Тейк-профит" for x in rows),
                    revisions=sum(e["kind"]=="plan" and not e["time"] for e in events),
                    caps=sum(e["kind"]=="plan" and bool(e["cap"]) for e in events))
                print(i,key,len(rows),flush=True)
    gates = {m:gate(results,mode,m) for m in RULES if m!="add"}
    return plain(dict(version=study.VERSION,protocol=PROTOCOL,proof=PROOFS[mode],results=results,curves=curves,
                stats=stats,books=books,checks=dict(checks),gate=gates,revised=data.get("revised",{}),
                months=data.get("months",{}) if mode=="wide" else {}))


def main(mode,verify):
    details = build(mode)
    path = HOME/(mode+"-details.z")
    if not verify:
        save(path,zlib.compress(encode(details),level=2))
    if digest(json.loads(zlib.decompress(path.read_bytes())))!=digest(details):
        raise ValueError("Расхождение при проверке H5")
    print("OK",mode,details["checks"],[m for m,x in details["gate"].items() if x["passed"]],digest(details))


if __name__=="__main__":
    main(sys.argv[1],"--verify" in sys.argv)
