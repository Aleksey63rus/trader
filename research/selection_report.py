"""H7. Сравнение на тех же местах и сделках независимо от результата счёта."""
from collections import Counter, defaultdict
import json
import random
from statistics import fmean
import sys
import zlib

import numpy as np

from market_data.snapshots import digest, encode
from research import management_report as h6
from research.adaptive_report import paired, SEED, number
from research.m1 import save
from research.selection_data import check, PROTOCOL, HOME, QUEUE
from research.selection_study import WINDOWS
from trend_models.selection import EXITS, RANKS, OWNERS, STATES

STUDY = "91ccbe0aa39ddecab589a5d588f4e5ebf577e0acbeeb7dbcd3d302bcc6089e5b"


def load():
    check()
    d = json.loads(zlib.decompress((HOME/"study.z").read_bytes()))
    if (digest(d)!=STUDY or d["protocol"]!=PROTOCOL or d["control"]!=h6.STUDY
            or d["source"]!=QUEUE or len(d["common"])!=1509 or len(d["proposals"])!=2066):
        raise ValueError("Неверный эксперимент H7")
    return d


def pick(ids,slots,lookup):
    used = set()
    chosen = []
    for k in ids:
        issuer = lookup[k]["issuer"]
        if issuer not in used and len(used)<slots:
            used.add(issuer)
            chosen.append(k)
    return chosen


def compare(rows,methods,base):
    changes = np.array([[r[m]-r[base] for m in methods] for r in rows])
    stats,_,quarters = paired(rows,changes)
    return [dict(method=m,n=len(rows),quarters=quarters,mean=number(fmean(q[m] for q in rows)),
                 better=int((changes[:,i]>1e-7).sum()),worse=int((changes[:,i]<-1e-7).sum()),**stats[i])
            for i,m in enumerate(methods)]


def competition(ledger,lookup,r):
    by = defaultdict(list)
    for t in ledger["decisions"]:
        by[t["day"]].append(t)
    contests,returns = [],[]
    counts = Counter()
    for day,signals in by.items():
        held = sorted(lookup[t["id"]]["issuer"] for t in ledger["trades"]
                      if t["entry"]<day<=t["exit"][:10])
        free = 3-len(held)
        ids = [s["id"] for s in signals if lookup[s["id"]]["issuer"] not in held]
        entered = [s["id"] for s in signals if s["action"]=="Вход"]
        if pick(ids,free,lookup)!=entered:
            raise ValueError("Отличаются места H6 "+day)
        if not free or len(ids)==len(entered):
            counts["full" if not free else "simple"]+=1
            continue
        counts["choice"]+=1
        counts["picks"]+=len(entered)
        counts["eligible"]+=len(ids)
        selected,values = {},dict(day=day)
        for m in RANKS:
            order = sorted(ids,key=lambda k:(-lookup[k][m],lookup[k]["symbol"]))
            selected[m] = pick(order,free,lookup)
            values[m] = fmean(r[k] for k in selected[m])
        contests.append(dict(day=day,held=held,slots=free,ids=ids,chosen=selected))
        returns.append(values)
    stats = compare(returns,list(RANKS)[1:],"alpha")
    rng = random.Random(SEED)
    noise = [fmean(fmean(r[k] for k in pick(rng.sample(t["ids"],len(t["ids"])),t["slots"],lookup))
                   for t in contests) for _ in range(1000)]
    counts["alpha"] = number(fmean(q["alpha"] for q in returns))
    for stat in stats:
        stat["changed"] = sum(set(c["chosen"]["alpha"])!=set(c["chosen"][stat["method"]]) for c in contests)
        stat["percentile"] = number(fmean(z<=stat["mean"] for z in noise))
    return dict(days=contests,values=returns,counts=dict(counts),stats=stats,
                lottery=list(map(number,np.quantile(noise,[.025,.5,.975]))))


def warning(c):
    out = c["outcomes"]
    wait,fast = out["wait"],out["fast"]
    events = wait["events"]
    if not events:
        return None
    first = events[0]
    return dict(id=c["id"],day=c["day"],side=c["side"],owner=c["owner"],state=c["state"],px=c["px"],
        alert=first["day"],peak=first["peak"],close=first["close"],action=first["action"],
        fast_exit=fast["exit"],wait_exit=wait["exit"],fast_px=fast["price"],wait_px=wait["price"],
        fast=fast["r"],wait=wait["r"],delta=number(wait["r"]-fast["r"]),
        rub=round(wait["net"]-fast["net"],2),delayed=wait["exit"]>fast["exit"],
        new_peak=wait["mfe"]>fast["mfe"]+1e-6,reason=wait["reason"],events=events)


def groups(data):
    exits,states,alerts,statistics = [],[],[],[]
    for period,(lo,hi) in WINDOWS.items():
        items = [c for c in data if lo<=c["day"] and c["end"]<=hi]
        for side in ("both","long","short"):
            rows = [c for c in items if side=="both" or c["side"]==(1 if side=="long" else -1)]
            values = [dict(day=q["day"],**{m:x["r"] for m,x in q["outcomes"].items()}) for q in rows]
            base = number(fmean(v["even"] for v in values))
            for t in compare(values,list(EXITS)[1:],"even"):
                exits.append(dict(period=period,side=side,base=base,**t))
            changed = [w for c in rows if (w:=warning(c))]
            if period=="all" and side=="both":
                alerts.extend(changed)
            delayed = [w for w in changed if w["delayed"]]
            info = dict(period=period,side=side,n=len(rows),alerts=len(changed),delayed=len(delayed),
                better=sum(w["delta"]>0 for w in delayed),worse=sum(w["delta"]<0 for w in delayed),
                new_peak=sum(w["new_peak"] for w in delayed),
                mean=number(fmean(w["delta"] for w in delayed)) if delayed else None)
            if side=="both":
                diffs = np.array([[c["outcomes"][m]["r"]-c["outcomes"]["fast"]["r"]
                                   for m in ("wait","early","late")] for c in rows])
                stat,_,_ = paired(rows,diffs)
                info.update(stat[0])
            statistics.append(info)
        for regime in STATES:
            for owner in OWNERS:
                for side in (1,-1):
                    sub = [r for r in items if r["state"]==regime and r["owner"]==owner and r["side"]==side]
                    if not sub:
                        continue
                    states.append(dict(period=period,state=regime,owner=owner,side=side,n=len(sub),
                        **{m:number(fmean(q["outcomes"][m]["r"] for q in sub)) for m in ("even","regime","sides")}))
    return exits,states,alerts,statistics


def run(verify):
    d = load()
    old = h6.load()
    lookup = {c["id"]:c for c in d["proposals"]}
    returns = {q["id"]:q["outcomes"]["even"]["r"] for q in d["common"]}
    contests = {p:competition(old["portfolios"][p+"/investor/both/even"],lookup,returns) for p in ("C","all")}
    exits,states,alerts,statistics = groups(d["common"])
    tests = []
    for period in WINDOWS:
        for fee in ("investor","trader"):
            prefix = period+"/"+fee+"/both/"
            total = d["accounts"][prefix+"total"]
            for m in ("even","regime"):
                base = d["accounts"][prefix+m]
                tests.append(dict(period=period,tariff=fee,control=m,
                    gain=number(total["pct"]-base["pct"]),draw=number(total["dd"]-base["dd"]),
                    passed=total["pct"]>base["pct"] and total["dd"]<=base["dd"]))
    result = dict(protocol=PROTOCOL,study=STUDY,competition=contests,exits=exits,states=states,
                  alerts=alerts,warnings=statistics,tests=tests,passed=all(r["passed"] for r in tests))
    path = HOME/"report.json"
    if not verify:
        save(path,encode(result))
    if path.read_bytes()!=encode(result):
        raise ValueError("Не воспроизведены проверки H7")
    print(digest(result),len(alerts),len(exits),len(states),sum(q["passed"] for q in tests))


if __name__=="__main__":
    run("--verify" in sys.argv)
