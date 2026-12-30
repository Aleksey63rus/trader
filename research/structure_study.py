"""H8. Счета по одному протоколу. Исходная версия H7 проверяется до уточнения выплат."""
from bisect import bisect_left
from collections import Counter,defaultdict
from decimal import Decimal
from math import isclose
from statistics import fmean
import json
import sys
import zlib

from backtesting.structure import Market,account,execute
from market_data.snapshots import digest,encode
from research.exit_rights import events
from research.fractal_hours import inputs
from research.m1 import save
from research.selection_challenge import probe
from research.selection_study import WINDOWS
from research.short_plan import source
from research.structure_data import PROTOCOL,FEATURES,HOME,dataset
from trend_models.structure import MODELS,budget

BENCH = "57ed11bacdaf21c83f5b5bb61e4ef134ba53cc0c94bcdd465be9157500eab6f7"
PRIMARY = ("control","own","core","fb4","fb8","fbDay","five","coreCash","fiveCash","touch","buyDay")


def benchmark():
    doc = json.loads((HOME/"bench.json").read_bytes())
    if doc["proof"]!=BENCH or digest({k:v for k,v in doc.items() if k!="proof"})!=BENCH:
        raise ValueError("Изменились пассивные ориентиры")
    return doc


def redistribute(days,streams,rows):
    sums,source_dates = defaultdict(Decimal),defaultdict(list)
    for q in rows:
        if q["evidence"]=="масштаб":
            continue
        i = bisect_left(days,q["ex"])
        if i==len(days):
            continue
        k = q["symbol"],days[i]
        sums[k] += Decimal(q["value"])
        source_dates[k].append(q["ex"])
    changes = []
    for (s,d),v in sorted(sums.items()):
        row = streams.get(s,{}).get(d)
        if not row:
            continue
        if not isclose(float(v),row["rights"]):
            changes.append(dict(symbol=s,ex=source_dates[s,d],day=d,before=row["rights"],after=float(v)))
            row["rights"] = float(v)
    return changes


def metrics(a):
    ts,ledger,reasons = a["trades"],a["ledger"],a["reasons"]
    if not isclose(100000+sum(q["net"] for q in ts)+a["interest"]-a["monthly"],a["nav"],abs_tol=.006):
        raise ValueError("Не сошлись начисления")
    out = {k:a[k] for k in ("nav","pct","dd","monthly","interest","sent","retryable","retries")}
    repeat = [t for t in ts if t["parent"]]
    return dict(out,n=len(ts),signals=sum(reasons.values()),sl=sum(t["reason"]=="SL" for t in ts),
        wins=sum(t["net"]>0 for t in ts),buyers=sum(t["side"]==1 for t in ts),
        sellers=sum(t["side"]==-1 for t in ts),long_net=round(sum(t["net"] for t in ts if t["side"]==1),2),
        short_net=round(sum(t["net"] for t in ts if t["side"]==-1),2),
        repeats=len(repeat),repeat_net=round(sum(t["net"] for t in repeat),2),
        sweep=sum(t["owner"]=="sweep" for t in ts),
        filtered=sum(reasons.get(k,0) for k in ("Риск выше 10%","Неверная сторона SL","Риск исчерпан")),
        **{k:round(sum(q[k] for q in ts),2) for k in ("fee","rights","borrow")},
        **{k:round(fmean(q[k] for q in ledger),4) for k in ("long","short","free_pct")})


def breakdown(key,trades):
    owners = defaultdict(list)
    for t in trades:
        owners[t["owner"],t["side"]].append(t)
    return [dict(account=key,owner=owner,side=side,n=len(rows),
            net=round(sum(t["net"] for t in rows),2),wins=sum(t["net"]>0 for t in rows),
            sl=sum(t["reason"]=="SL" for t in rows),
            distance=round(100*fmean(abs(t["sl"]/t["price"]-1) for t in rows),4),
            avg_r=round(fmean(t["r"] for t in rows),5))
            for (owner,side),rows in owners.items()]


def paired(market,items):
    """Устранить отбор конкурирующих бумаг, размер и состав портфеля как причины разницы."""
    results,excluded = [],Counter()
    for c in items:
        bars = market.tape[c["symbol"]][c["start"]]["bars"]
        op = next((r[1] for r in bars if r[0]=="10:00"),None)
        plans = [budget(c,MODELS[k][1],op,100000,100000,0) for k in ("control","own")]
        quantity = min(p["n"] for p in plans)
        if not quantity:
            excluded[next(p["why"] for p in plans if not p["n"])] += 1
            continue
        row = {k:c[k] for k in ("id","day","end","symbol","owner","side")}
        for code,plan in zip(("old","new"),plans):
            q,action,_ = execute(c,dict(plan,n=quantity),bars,"investor")
            if not q:
                if code=="new":
                    raise ValueError("Исполнение пары разошлось")
                excluded[action] += 1
                break
            if code=="old":
                row.update(entry=q["start"]+" "+q["tag"],price=q["px"],qty=q["quantity"])
            elif (q["px"],q["quantity"])!=(row["price"],row["qty"]):
                raise ValueError("Изменился общий вход")
            res = market.simulate(q,"investor",0)
            for key in ("sl","exit","price","reason","net","mfe"):
                row[code+"_"+key] = res[key]
        else:
            row["diff"] = round(row["new_net"]-row["old_net"],5)
            results.append(row)
    if len(results)+sum(excluded.values())!=len(items):
        raise ValueError("Неполное покрытие пар")
    return results,dict(excluded)


def run(verify=False):
    data = dataset()
    b = benchmark()
    market = Market(data,b["rates"])
    core,fb = market.signals(data["cases"]),market.signals(data["extra"])
    portions = {}
    for p,(lo,hi) in WINDOWS.items():
        if [d for d in data["days"] if lo<=d<=hi]!=b["dates"][p]:
            raise ValueError("Другой календарь")
        portions[p] = tuple([r for r in items if lo<=r["day"] and r["end"]<=hi] for items in (core,fb))
    reference = {}
    for q in probe()["rows"]:
        if q["test"]!="post" or q["method"]!="qualityIndex":
            continue
        p,t = q["period"],q["tariff"]
        a = account(market,portions[p][0],b["dates"][p],MODELS["control"][1],t)
        if any(q[k]!=a[k] for k in ("pct","nav","dd")) or q["n"]!=len(a["trades"]):
            raise ValueError("Расхождение H7 "+p+t+" "+str(a["pct"])+" "+str(q["pct"]))
        reference[p+"/"+t] = metrics(a)
    changes = redistribute(data["days"],market.tape,events(inputs(),source()[2])[0])
    market.memo.clear()
    pairs,excluded = paired(market,core)
    print("H7",len(reference),"уточнения прав",len(changes),flush=True)
    stats,curves,details,groups,reasons = {},{},{},[],{}
    for p,(orig,added) in portions.items():
        for tariff in ("investor","trader"):
            for m,(_,config) in MODELS.items():
                signals = (orig if config.only!="sweep" else [])+(added if config.fb else [])
                if config.buy_sweeps_only:
                    signals = [r for r in signals if r["owner"]!="sweep" or r["side"]==1]
                for side in (("both","long","short") if m in PRIMARY and p in ("C","all") else ("both",)):
                    items = signals if side=="both" else [r for r in signals if r["side"]==(1 if side=="long" else -1)]
                    k = "/".join([p,tariff,side,m])
                    keep = side=="both" and (m in PRIMARY or p=="C" and tariff=="investor")
                    a = account(market,items,b["dates"][p],config,tariff,keep)
                    stats[k] = metrics(a)
                    curves[k] = a["curve"]
                    reasons[k] = a["reasons"]
                    groups.extend(breakdown(k,a["trades"]))
                    if keep:
                        details[k] = {f:a[f] for f in ("decisions","ledger","trades","changes")}
        print(p,len(orig),len(added),len(stats),len(details),flush=True)
    out = dict(protocol=PROTOCOL,features=FEATURES,bench=BENCH,accounts=stats,curves=curves,
               reference=reference,rights=changes,groups=groups,detail=details,reasons=reasons,
               pairs=pairs,excluded=excluded,
               signals=[{k:r[k] for k in ("id","symbol","owner","side","day","start","end","sector",
                        "breadth","universe","peer_count","peer_rs","base","priority","peer_points",
                        "adx_points","volume_points","break_points","broad_points","tick","lot",
                        "ref_day","ref","threshold") if k in r} for r in core+fb])
    raw = encode(out)
    path = HOME/"study_v3.z"
    if not verify:
        save(path,zlib.compress(raw,2))
    if zlib.decompress(path.read_bytes())!=raw:
        raise ValueError("Другой результат H8")
    print("OK",digest(out),len(raw))


if __name__=="__main__":
    run("--verify" in sys.argv)
