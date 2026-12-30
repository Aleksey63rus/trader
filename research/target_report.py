"""H4. Окна после выхода, сверка сигналов и повторный подсчёт денег по частям."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
from statistics import mean, median
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from backtesting.targets import EXTRA, RETRY, RULES, PART, FIXED, ADAPT
from market_data.m5_terms import conditions
from market_data.snapshots import digest, encode
from research.exit_moves import Minutes, summary
from research.m1 import save
from research.pa_moex_publish import interval, sensitivity, trades
from research.target_study import HOME, PROTOCOL, FEES, NAMES, config, prepare, grid, file
from risk.sizing import grid as align

STUDY = "2c3c0ae0f83fe6f8a6205a9bd518ad7dbb5ce73641eb182682cc205d3d3ea596"
LOCKED = "a616c6a910e0ed582e7778d69179ec2c2c725d67cb88e725f85480aabb37ab3c"
WINDOWS = (1,3,5,10,20)


def read():
    cfg=config()
    root=HOME/digest(cfg)
    report=json.loads((root/"study.json").read_bytes())
    locked=json.loads((HOME/"locked.json").read_bytes())
    if (digest(report)!=STUDY or digest(locked)!=LOCKED or report["failed"]
            or report["registration"]!=root.name or digest(json.loads((root/"registration.json").read_bytes()))!=root.name):
        raise ValueError("Подмена архива H4")
    return root,report["results"],locked


def following(days,bars,blocked,item,price):
    """Высокая и низкая цена дня выхода намеренно не попадают в будущие окна."""
    day=item["end"][:10]
    j=bisect_right(days,day)
    if not j or days[j-1]!=day or price<=0:
        raise ValueError("Недопустимая дата или цена выхода")
    side=item["side"]
    result=[]
    for n in WINDOWS:
        span=days[j:j+n]
        if len(span)!=n or not all(d in bars for d in span):
            result.append(dict(n=n,day=None,state="pending" if len(span)<n else "gap"))
            continue
        mark=span[-1]
        best=max(float(bars[d]["high" if side>0 else "low"])*side for d in span)*side
        worst=min(float(bars[d]["low" if side>0 else "high"])*side for d in span)*side
        close=float(bars[mark]["close"])
        def pct(x):
            return round(100*side*(x-price)/price,6)
        result.append(dict(n=n,day=mark,state="ok",close=close,pct=pct(close),
             favorable=max(0,pct(best)),adverse=max(0,-pct(worst)),best=best,worst=worst,
             beyond_entry=side*(close-item["entry"])>0,new_peak=side*(best-item["best"])>0,
             action=any(d in blocked for d in span)))
    return result


def stats_after(rows):
    result=[]
    for n in WINDOWS:
        group=[x for item in rows for x in item["after"] if x["n"]==n]
        ready=[x for x in group if x["state"]=="ok"]
        item=dict(n=n,count=len(ready),pending=len(group)-len(ready))
        if ready:
            moves=[x["pct"] for x in ready]
            clean=[x["pct"] for x in ready if not x["action"]]
            item.update(positive=sum(x>0 for x in moves),average=round(mean(moves),5),
                 median=round(median(moves),5),new_peak=sum(x["new_peak"] for x in ready),
                 recovered=sum(x["beyond_entry"] for x in ready),actions=len(moves)-len(clean),
                 clean=round(mean(clean),5) if clean else None,
                 better=round(median(x["favorable"] for x in ready),5),
                 worse=round(median(x["adverse"] for x in ready),5))
        result.append(item)
    return result


def audit_log(t,raw,v,tape):
    """Проверяем перенос, порядок касаний, допустимые объёмы, связь с повторным входом."""
    opened,closed,events={},{},defaultdict(list)
    for row in raw["days"]:
        for e in row["events"]:
            if e["kind"] not in ("entry","exit"):
                continue
            src=e["source"]
            stamp=row["day"]+" "+e["time"]
            (opened if e["kind"]=="entry" else closed)[src]=stamp
            events[src].append(dict(day=row["day"],**e))
    by=defaultdict(list)
    parents={}
    checked=Counter()
    for e in raw["log"]:
        src=e["source"]
        by[src].append(e)
        if e["kind"]=="retry" and e["candidate"]:
            day=closed[src][:10]
            if (src in parents or not 1<=e["elapsed"]<=5 or events[src][-1]["reason"]!="Защита" or
                    v.number[e["day"]]-v.number[day]!=e["elapsed"] or
                    v.rows[e["symbol"]][e["day"]]["close"]<=v.rows[e["symbol"]][day]["high"]):
                raise ValueError("Повтор без пробоя")
            parents[e["candidate"]]=src
            checked["retries"]+=1
    for src,start in opened.items():
        lines=by[src]
        entries=[e for e in events[src] if e["kind"]=="entry"]
        first=entries[0]
        side,s=first["side"],first["symbol"]
        qty=sum(x["quantity"] for x in entries)
        entry=sum(x["quantity"]*D(x["price"]) for x in entries)/qty
        sl=D(first["stop"])
        plan=[e for e in lines if e["kind"]=="plan"]
        if t.version in PART+FIXED:
            if len(entries)!=len(plan) or plan[-1]["qty"]!=qty or D(plan[-1]["entry"])!=entry:
                raise ValueError("Не совпал план")
            q=plan[-1]
            targets=q["levels"]
            if t.version in PART:
                count=qty//q["lot"]
                size=min((count-1)//2,int(count*.3+.5))*q["lot"]
                if bool(size)!=bool(targets) or targets and [x[1] for x in targets]!=[size,size]:
                    raise ValueError("Доли фиксации")
            for i,(price,n) in enumerate(targets,1):
                if t.version.startswith("fib"):
                    a,b,x,y,ext=q["leg"]
                    wanted=D(x)+(D(y)-D(x))*int(t.version[3:])/1000
                    if not a<b<src.split("/")[1] or (wanted-D(ext))*side<=0:
                        raise ValueError("Некорректная проекция")
                else:
                    wanted=entry+(entry-sl)*(i if t.version in PART else int(t.version[2:]))
                if D(price)!=align(wanted,D(q["tick"]),up=side>0) or n<=0 or n>qty:
                    raise ValueError("Цель")
            checked["plans"]+=1
        touches=[]
        frame=8 if t.version!="four" else 4
        for e in lines:
            kind=e["kind"]
            stamp=e["day"]+" "+e["time"]
            if kind=="switch":
                if t.version not in ADAPT or frame!=e["old"]:
                    raise ValueError("Смена интервала")
                frame=e["new"]
                checked["switches"]+=1
            if kind=="move":
                if stamp<=start or (D(e["stop"])-sl)*side<=0:
                    raise ValueError("Ослабление защиты")
                sl=D(e["stop"])
                if "frame" in e:
                    if not start<e["known"]<=stamp or e["frame"]!=frame:
                        raise ValueError("Фрактал из будущего")
                    points=v.levels[s,frame][e["day"],side]
                    pivot,=[q for tag,q in points if q.known==e["known"] and tag<=e["time"]]
                    chosen=(min if side>0 else max)(pivot.level,pivot.previous)
                    tick=D(e["tick"])
                    if sl!=align(chosen,tick,up=side<0)-side*tick:
                        raise ValueError("Цена фрактала")
                checked["moves"]+=1
            if kind=="target":
                if stamp<=start or e["number"]!=len(touches)+1:
                    raise ValueError("Порядок целей")
                price,n=targets[len(touches)]
                bar,=[r for r in tape.rows(s,e["day"]) if r[0]==e["time"]]
                if (float(price)!=e["price"] or n!=e["qty"] or
                        (D(str(bar[2 if side>0 else 3]))-D(price))*side<0 or
                        (D(str(bar[3 if side>0 else 2]))-sl)*side<=0):
                    raise ValueError("Цель или защита")
                touches.append((stamp,n))
                checked["hits"]+=1
        sold=0
        for e in events[src]:
            if e["reason"] in ("Часть","Тейк-профит"):
                sold+=e["quantity"]
                if sold>sum(n for when,n in touches if when<e["day"]+" "+e["time"]):
                    raise ValueError("Исполнение без касания")
                checked["target_fills"]+=1
    return checked,events,by,parents

def stop_time(item, days, tape):
    s=item["symbol"]
    side=item["side"]
    sl=D(str(item["fills"][0]["stop"]))
    moves=iter(e for e in item["log"] if e["kind"]=="move")
    change=next(moves,None)
    for d in days[bisect_right(days,item["start"][:10])-1:bisect_right(days,item["end"][:10])]:
        sl=align(sl,conditions(s,d)[1],up=side<0)
        for bar in tape.rows(s,d):
            stamp=d+" "+bar[0]
            if stamp<item["start"] or stamp>=item["end"]:
                continue
            if change and change["day"]+" "+change["time"]==stamp and "frame" in change:
                while change and change["day"]+" "+change["time"]==stamp and "frame" in change:
                    sl=D(change["stop"])
                    change=next(moves,None)
            if side*(bar[3 if side>0 else 2]-float(sl))<=0:
                return stamp
            if change and change["day"]+" "+change["time"]==stamp:
                sl=D(change["stop"])
                change=next(moves,None)
    raise ValueError("Нет касания "+item["source"])


def enrich(key,rows,events,logs,parents,days,v,tape):
    counts=Counter()
    for item in rows:
        src=item["source"]
        fills=events[src]
        item["fills"]=[{k:e[k] for k in ("day","time","kind","price","quantity","fee","stop","reason")}
                       for e in fills]
        item["parent"]=parents.get(src)
        item["log"]=logs[src]
        item["after"]=[]
        item["touch"]=None
        if item["reason"]=="Защита":
            item["touch"]=stop_time(item,days,tape)
            s=item["symbol"]
            ex={d for symbol,d in v.blocked if symbol==s}
            item["after"]=following(days,v.rows[s],ex,item,float(fills[-1]["price"]))
        plans=[e for e in logs[src] if e["kind"]=="plan"]
        if plans:
            counts["skipped" if plans[-1]["skip"] else "planned"]+=1
        hits=sum(e["kind"]=="target" for e in logs[src])
        if hits:
            counts["one"]+=1
        if hits>1:
            counts["two"]+=1
        if any(e["reason"] in ("Тейк-профит","Часть") for e in fills):
            counts["executed"]+=1
        counts["partial"]+=item["partial"]
    ret=[x for x in rows if x["parent"]]
    return dict(**counts,requests=len(parents),returns=len(ret),won=sum(x["net"]>0 for x in ret),
                retry_net=round(sum(x["net"] for x in ret),2))


def build():
    root,results,direct=read()
    v=prepare()
    calendar=sorted(v.main)
    base,books,stats,curves={},{},{},{}
    checks=Counter()
    remaining=[]
    with ExitStack() as stack:
        tape=Tape(stack)
        measure=Minutes(tape,calendar)
        for i,t in enumerate(grid()):
            key=t.key
            stat=results[key]
            data=json.loads(zlib.decompress(file(root,t).read_bytes()))
            if digest(data)!=stat["proof"] or digest(data["days"])!=stat["daily_proof"]:
                raise ValueError(key)
            tally,fills,logs,parents=audit_log(t,data,v,tape)
            checks.update(tally)
            days=data["days"]
            curve=[float(r["equity"]) for r in days]
            ref=Test(t.period,t.tariff,version=RETRY.get(t.version,"add"),side=t.side,case=t.case).key
            if t.version in ("add","eight","pieces"):
                base[key]=curve
            other=results[ref]
            band=interval(curve,base[ref])
            stat.update(reference=ref,delta=round(stat["net_pct"]-other["net_pct"],6),
                        change_dd=round(stat["drawdown_pct"]-other["drawdown_pct"],6),
                        ci_low=band["low"],ci_high=band["high"])
            positions=trades(key,days,{s:v.rows[s][days[-1]["day"]]["close"] for s in NAMES})
            stat.update(sensitivity(positions,stat))
            remaining.extend(x for x in positions if x["remaining"])
            if t.period=="all" and t.case=="base" and t.side=="both":
                rows=measure.all(positions,days)
                books[key]=rows
                counts=enrich(key,rows,fills,logs,parents,calendar,v,tape)
                stats[key]=dict(summary(rows),targets=counts,
                    after={n:stats_after([x for x in rows if not side or x["side"]==side])
                           for n,side in (("both",0),("long",1),("short",-1))})
                curves[key]=[[r["day"],float(r["equity"])] for r in days]
                print(i,key,len(rows),flush=True)
    gate={}
    for m in EXTRA:
        if m=="add":
            continue
        subset=[x for x in results.values() if x["model"]==m and x["side"]=="both" and
                (x["period"] in ("A","B") or x["scenario"].startswith("no-"))]
        gate[m]=len(subset)==18 and all(x["delta"]>0 and (x["period"]=="all" or
                                      x["ci_low"]>0 and x["change_dd"]<=0) for x in subset)
    return plain(dict(results=results,stats=stats,books=books,curves=curves,remaining=remaining,
                      direct=direct,checks=dict(checks),gate=gate,protocol=PROTOCOL,study=STUDY))


if __name__=="__main__":
    details=build()
    path=HOME/"details.z"
    if "--verify" not in sys.argv:
        save(path,zlib.compress(encode(details),level=2))
    if digest(json.loads(zlib.decompress(path.read_bytes())))!=digest(details):
        raise ValueError("Повтор расходится")
    print("OK",details["checks"],details["gate"],digest(details))
