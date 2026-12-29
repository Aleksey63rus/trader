"""Независимая сверка движения цены, сигнала переноса и истории счёта."""
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib
from collections import defaultdict

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from market_data.snapshots import digest,encode
from research.exit_moves import Minutes, summary
from research.exit_study import HOME, PROTOCOL, grid, inputs, file, FEES
from research.m1 import save
from research.pa_moex_publish import interval,trades,sensitivity

PRIMARY="a98793e4fa1082c825a4b9a2777b2a54b239f4a76a92ef5c122d21d15ea5460d"


def read():
    root=HOME/(HOME/"registration").read_text()
    report=json.loads((root/"study.json").read_bytes())
    cfg=json.loads((root/"registration.json").read_bytes())
    if (digest(report)!=PRIMARY or report["failed"] or digest(cfg)!=root.name or
        cfg["protocol"]!=PROTOCOL or cfg["tests"]!=[t.key for t in grid()] or
        set(report["results"])!=set(cfg["tests"])):
        raise ValueError("Расчёты не совпадают")
    return root,report


def check_even(moves,history,days,logs):
    # Повторно находим касание 1R по первичным минутам, без доступа к Tracker.
    by=defaultdict(list)
    for d in days:
        for e in d["events"]:
            if e["kind"] in ("entry","exit"):
                by[e["source"]].append((d["day"]+" "+e["time"],e))
    lookup={x["source"]:x for x in logs if x["kind"]=="move"}
    if len(lookup)!=len(logs):
        raise ValueError("Неоднократное включение")
    checked=0
    for m in history:
        source=m["source"]
        records=by[source]
        orders=[r for r,e in records if e["kind"]=="entry"]
        first=orders[-1]
        end=m["end"]
        q=sum(e["quantity"] for _,e in records if e["kind"]=="entry")
        px=sum(e["quantity"]*D(e["price"]) for _,e in records if e["kind"]=="entry")/q
        stop=D(records[0][1]["stop"])
        ev=lookup.get(source)
        side=m["side"]
        if ev:
            pos=ev["day"]+" "+ev["time"]
            if not first<pos<end or (D(ev["stop"])-stop)*side<=0 or (D(ev["stop"])-px)*side>0:
                raise ValueError("Ошибочный перенос "+source)
            for day in moves.main:
                if day<first[:10] or day>pos[:10]:
                    continue
                for r in moves.tape.rows(m["symbol"],day):
                    when=day+" "+r[0]
                    if first<when<=pos:
                        best=D(str(r[2 if side>0 else 3]))
                        worst=D(str(r[3 if side>0 else 2]))
                        if ((worst-stop)*side<=0 or ((best-px)*side>=(px-stop)*side)!=(when==pos)):
                            raise ValueError("Не первое касание "+source)
            if m["reason"]=="Защита":
                if not any(pos<d+" "+r[0]<end and (D(str(r[3 if side>0 else 2]))-D(ev["stop"]))*side<=0
                      for d in moves.main if pos[:10]<=d<=end[:10] for r in moves.tape.rows(m["symbol"],d)):
                    raise ValueError("Закрытие до касания "+source)
            checked+=1
    return checked


def pairs(base,other,regimes):
    lookup={x["source"]:x for x in other}
    common=[]
    for x in base:
        y=lookup.get(x["source"])
        if y and y["side"]==x["side"] and y["start"]==x["start"]:
            common.append(dict(source=x["source"],side=x["side"],day=x["start"][:10],
                base=x["net"],changed=y["net"],exit_before=x["end"],exit_after=y["end"],
                same_size=x["quantity"]==y["quantity"],change=round(y["net"]-x["net"],2),
                regime=regimes.get(x["source"].split("/")[1])))
    return common


def build():
    data=inputs()
    root,rep=read()
    results=rep["results"]
    curves,days_at,records,logs={},{},{},[]
    refs={}
    checks=0
    with ExitStack() as stack:
        moves=Minutes(Tape(stack),data["dates"])
        for t in grid():
            key=t.key
            stat=results[key]
            raw=json.loads(zlib.decompress(file(root,t).read_bytes()))
            if digest(raw)!=stat["proof"]:
                raise ValueError(key)
            days=raw["days"]
            dates=[r["day"] for r in days]
            if dates!=days_at.setdefault(t.period,dates):
                raise ValueError("Календари")
            curve=[float(x["equity"]) for x in days]
            if t.version=="add":
                refs[key]=curve
            band=interval(curve,refs[stat["reference"]])
            base=results[stat["reference"]]
            stat.update(delta=round(stat["net_pct"]-base["net_pct"],6),
                change_dd=round(stat["drawdown_pct"]-base["drawdown_pct"],6),
                ci_low=band["low"],ci_high=band["high"])
            if t.case!="base":
                continue
            curves[key]=[*curve[:-1:5],curve[-1]]
            book=trades(key,days,{s:v[dates[-1]][3] for s,v in data["series"].items() if dates[-1] in v})
            stat.update(sensitivity(book,stat))
            history=moves.all(book,days)
            if len(history)!=stat["completed"] or len(book)!=stat["buys"]+stat["opened"]:
                raise ValueError("Количество позиций")
            records[key]=history
            if t.version=="even":
                checks+=check_even(moves,history,days,raw["log"])
            for x in raw["log"]:
                logs.append(dict(key=key,**x))
            if t.period=="all" and t.side=="both":
                print(key,len(history),flush=True)
    branches=[x for x in results.values() if x["model"]=="even" and x["side"]=="both" and
                (x["period"] in ("A","B") or x["scenario"].startswith("no-"))]
    passed=len(branches)==18 and all(x["delta"]>0 and
        (x["period"]=="all" or x["change_dd"]<=0 and x["ci_low"]>0) for x in branches)
    matched=[]
    for fee in FEES:
        base,other=[records[Test("all",fee,version=n).key] for n in ("add","even")]
        matched.extend(dict(tariff=fee,**x) for x in pairs(base,other,rep["regimes"]))
    return plain(dict(results=results,checks=checks,passed=passed,matches=matched,
        curves=curves,timeline={p:[*q[:-1:5],q[-1]] for p,q in days_at.items()},
        records=records,logs=logs,regimes=rep["regimes"],
        stats={k:summary(v) for k,v in records.items()}))


if __name__=="__main__":
    result=build()
    key=digest(result)
    path=HOME/"moves.z"
    if "--verify" not in sys.argv:
        save(path,zlib.compress(encode(result),level=2))
    if digest(json.loads(zlib.decompress(path.read_bytes())))!=key:
        raise ValueError("Расхождение движений")
    print("OK",key,result["checks"],result["passed"])
