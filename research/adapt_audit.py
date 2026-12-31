"""H9. Общие входы, неопределённость по кварталам и вклад состава очереди."""
from collections import Counter,defaultdict
import json
import random
from statistics import fmean,median
import sys
import zlib

from backtesting.adapt import MODELS,queue
from backtesting.structure import account
from market_data.snapshots import digest,encode
from research.adapt_data import prepare
from research.adapt_study import HOME,PROTOCOL,MINUTE,CHOICE,load_choice,audit,metrics,WINDOWS
from research.m1 import save
from trend_models.adapt import LABELS
from trend_models.structure import LABELS as OWNERS

PORTFOLIOS = "988779ccbfef8302334aa9c14e61f90f46c498a6d25fec9dfa057f0771719ba3"


def load():
    choices = load_choice()
    minute = json.loads((HOME/"minute.json").read_bytes())
    study = json.loads(zlib.decompress((HOME/"portfolios.z").read_bytes()))
    if (digest(study)!=PORTFOLIOS or study["choice"]!=CHOICE or digest(minute)!=MINUTE or
            minute["protocol"]!=PROTOCOL or study["protocol"]!=PROTOCOL):
        raise ValueError("Нарушена версия H9")
    return choices,minute,study


def paired_methods(c):
    a,b = c["fixed"],c["rolling"]
    methods = dict(main=(a["stop"],a["frame"]),rolling=(b["stop"],b["frame"]),
        rule=("own",a["rule"]),learnSL=(a["stop"],a["rule"]),learnTime=("own",a["timing"]),
        static=("own",0),pad=("pad",0),zone=("zone",0),pct=("pct",0),
        f4=("own",4),f8=("own",8),f24=("own",24),f168=("own",168))
    return {k:LABELS.index(m+"/"+str(t)) for k,(m,t) in methods.items()}


def blocks(data,n=2000):
    """Повторная выборка целых кварталов по дате сигнала, сохраняем все идеи квартала."""
    by = defaultdict(list)
    for d,value in data:
        by[d[:4],(int(d[5:7])-1)//3].append(value)
    pairs = [(sum(v),len(v)) for _,v in sorted(by.items())]
    if len(pairs)<4:
        return dict(quarters=len(pairs),lo=None,hi=None)
    rng = random.Random(91231)
    draws = []
    for _ in range(n):
        run = rng.choices(pairs,k=len(pairs))
        draws.append(sum(v for v,_ in run)/sum(m for _,m in run))
    draws.sort()
    return dict(quarters=len(pairs),lo=draws[int(n*.025)],hi=draws[int(n*.975)-1])


def summarize(learning):
    choices = {q["id"]:paired_methods(q) for q in learning["cards"]}
    by,intervals = [],[]
    for p,(lo,hi) in WINDOWS.items():
        pool = [q for q in learning["examples"] if lo<=q["day"] and q["end"]<=hi]
        for owner in ["four",*OWNERS]:
            rows = [q for q in pool if (q["owner"]!="sweep" if owner=="four" else q["owner"]==owner)]
            if not rows:
                continue
            groups = {k:[q["outcomes"][choices[q["id"]][k]] for q in rows] for k in choices[rows[0]["id"]]}
            for method,results in groups.items():
                nr = [q["r"] for q in results]
                pct = [q["pct"] for q in results]
                by.append(dict(period=p,owner=owner,method=method,n=len(rows),mean=fmean(pct),
                    median=median(pct),mean_r=fmean(nr),worst=min(pct),wins=sum(z>0 for z in pct),
                    sl=sum(q["reason"]=="SL" for q in results),moves=sum(q["moves"] for q in results),
                    changed=sum(z["net"]!=t["net"] for z,t in zip(results,groups["rule"]))))
            if p in ("all","C","B"):
                for other in ("rule","static","pct"):
                    delta = [(q["day"],a["pct"]-b["pct"]) for q,a,b in zip(rows,groups["main"],groups[other])]
                    intervals.append(dict(period=p,owner=owner,versus=other,n=len(rows),
                         delta=fmean(v for _,v in delta),up=sum(v>0 for _,v in delta),
                         down=sum(v<0 for _,v in delta),**blocks(delta)))
    return by,intervals


def bridge(left,right):
    a,b = ({t["id"]:t for t in group} for group in (left,right))
    out = []
    for k in sorted(a.keys()|b.keys()):
        one,two = a.get(k,{}),b.get(k,{})
        diff = two.get("net",0)-one.get("net",0)
        typ = ("Общие" if one and two else "Вытеснены или пропущены" if one else
               "Ложный пробой" if two["owner"]=="sweep" else "Дополнительные исходные")
        out.append(dict(id=k,group=typ,old=one.get("net"),new=two.get("net"),diff=diff,
                        old_qty=one.get("qty"),new_qty=two.get("qty")))
    return out


def compare(d):
    tests = []
    for p in ("C","all"):
        for t in ("investor","trader"):
            base = p+"/"+t+"/both/"
            new = d["accounts"][base+"main"]
            for m in ("control","core","rule","static"):
                r = d["accounts"][base+m]
                tests.append(dict(period=p,fee=t,versus=m,gain=new["pct"]-r["pct"],
                    draw=new["dd"]-r["dd"],passed=new["pct"]>r["pct"] and new["dd"]<=r["dd"]))
    return tests


def run(verify=False):
    learners,_,study = load()
    by,intervals = summarize(learners)
    gaps = []
    for p in ("C","all"):
        base = p+"/investor/both/"
        rows = bridge(*(study["details"][base+m]["trades"] for m in ("main","blend")))
        if abs(sum(r["diff"] for r in rows)-study["accounts"][base+"blend"]["nav"]+
                study["accounts"][base+"main"]["nav"])>.011:
            raise ValueError("Разница очередей")
        gaps.extend(dict(period=p,**r) for r in rows)
    cards = {c["id"]:c for c in learners["cards"]}
    b,m,items = prepare()
    drops = []
    for p in ("C","all"):
        lo,hi = WINDOWS[p]
        pool = [q for q in items if q["owner"]!="sweep" and lo<=q["day"] and q["end"]<=hi]
        for c in pool:
            c["decision"] = cards[c["id"]]
        for issuer in sorted({c["issuer"] for c in pool}):
            cases = [c for c in pool if c["issuer"]!=issuer]
            for code in ("main","rule"):
                r = account(m,cases,b["dates"][p],MODELS[code][1],"investor",True,planner=queue)
                audit(code,r)
                drops.append(dict(period=p,issuer=issuer,model=code,**metrics(r)))
        print(p,len(drops),flush=True)
        m.memo.clear()
    body = dict(source=PORTFOLIOS,protocol=PROTOCOL,groups=by,intervals=intervals,
                drops=drops,bridge=gaps,tests=compare(study))
    dest = HOME/"audit.json"
    if not verify:
        save(dest,encode(body))
    if dest.read_bytes()!=encode(body):
        raise ValueError("Аудит не совпал")
    print(digest(body),len(by),len(gaps))


if __name__=="__main__":
    run("--verify" in sys.argv)
