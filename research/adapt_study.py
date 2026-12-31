"""H9. Раздельные счета, исходное исполнение H8 и оценка финансовых ограничений."""
from collections import Counter
from math import isclose
from statistics import fmean
import json
import sys
import zlib

from backtesting.adapt import MODELS,PRIMARY,Plan,queue,include
from backtesting.structure import account,batch
from market_data.snapshots import digest,encode
from research.adapt_data import prepare,snapshot
from research.adapt_sweep import HOME,H8,PROTOCOL,check
from research.m1 import save
from research.structure_publish import STUDY
from research.structure_study import metrics,breakdown,WINDOWS

CHOICE = "4a1cd54cda27be6d12c6a2ecdca543f39c101e99eaae526e457cbf3718c7070f"
MINUTE = "b409f3ae12d6a5b9f8cae0cf1df8897bc6c3dc32cfcbf7647d701ee9fc7f7148"


def load_choice():
    check()
    data = json.loads(zlib.decompress((HOME/"decisions.z").read_bytes()))
    if digest(data)!=CHOICE or data["protocol"]!=PROTOCOL:
        raise ValueError("Решения H9 изменены")
    return data


def extended(a):
    summary = metrics(a)
    records = a["ledger"]
    return dict(summary,gross=round(fmean(r["long"]+r["short"] for r in records),4),
                peak_load=round(max(r["long"]+r["short"] for r in records),4),
                worst=min((r["net"] for r in a["trades"]),default=None),
                moves=sum(r.get("moves",0) for r in a["trades"]),
                idle=sum(r["opened"]==0 for r in records),
                risk_over=sum(r["net"]<-r["risk"] for r in a["trades"]))


def audit(key,a):
    entry = {r["id"]:r for r in a["decisions"] if r["action"]=="Вход"}
    if len(entry)!=len(a["trades"]):
        raise ValueError("Повтор исполнения "+key)
    by_id = {q["id"]:q for q in a["trades"]}
    active = {}
    for t in a["trades"]:
        r = entry[t["id"]]
        net = t["side"]*(t["exit_price"]-t["price"])*t["qty"]-t["fee"]-t["borrow"]+t["rights"]
        if (abs(net-t["net"])>.001+.00000001*t["qty"] or t["risk"]>r["budget"]+.001 or
                t["signal"]>=t["entry"][:10] or t["entry"]>=t["exit"] or
                not isclose((t["price"]-t["sl"])*t["side"]*t["qty"],t["risk"],abs_tol=.001)):
            raise ValueError("Нарушение риска или расчёта "+key+t["id"])
    for q in a["changes"]:
        t = by_id[q["id"]]
        old = active.get(q["id"])
        if (not t["entry"]<=q["active"]<=t["exit"] or q["known"]>q["active"]
                or old is not None and (q["level"]-old)*t["side"]<=0):
            raise ValueError("Порядок переносов "+key+t["id"])
        active[q["id"]] = q["level"]
    if any(active[t["id"]]!=t["last"] for t in a["trades"]):
        raise ValueError("Нет последнего SL")


def run(verify=False):
    learning = load_choice()
    cards = {q["id"]:q for q in learning["cards"]}
    old = json.loads(zlib.decompress((H8/"study_v3.z").read_bytes()))
    if digest(old)!=STUDY:
        raise ValueError("Архив H8")
    targets = old["accounts"]
    del old,learning
    b,market,items = prepare()
    for c in items:
        q = cards[c["id"]]
        if snapshot(c)!={k:v for k,v in q.items() if k not in ("fixed","rolling")}:
            raise ValueError("Снимок сигнала "+c["id"])
        c["decision"] = {k:q[k] for k in ("fixed","rolling")}
    summary,curves,details,groups,reasons,verified = {},{},{},[],{},[]
    robustness = []
    for p,(lo,hi) in WINDOWS.items():
        dates = b["dates"][p]
        pool = [c for c in items if lo<=c["day"] and c["end"]<=hi]
        for tariff in ("investor","trader"):
            for name,(_,config) in MODELS.items():
                cases = [c for c in pool if include(c,config)]
                planner = queue if isinstance(config,Plan) else batch
                sides = ("both","long","short") if name in PRIMARY and p in ("C","all") else ("both",)
                for side in sides:
                    chosen = cases if side=="both" else [c for c in cases if c["side"]==(1 if side=="long" else -1)]
                    k = "/".join((p,tariff,side,name))
                    a = account(market,chosen,dates,config,tariff,True,planner=planner)
                    audit(k,a)
                    summary[k] = extended(a)
                    reasons[k] = a["reasons"]
                    curves[k] = a["curve"]
                    groups.extend(breakdown(k,a["trades"]))
                    if side=="both" and (name in ("main","blend","rule") or p=="C" and tariff=="investor"):
                        details[k] = {q:a[q] for q in ("decisions","trades","ledger","changes")}
                    if side=="both" and name in ("control","own","core","five","h7cash","h8cash","directions"):
                        prior = dict(h7cash="controlCash",h8cash="coreCash",directions="rank").get(name,name)
                        expected = targets[p+"/"+tariff+"/both/"+prior]
                        if metrics(a)!=expected:
                            raise ValueError("Нет соответствия с H8 "+k)
                        verified.append(k)
                if name in ("main","control","core","blend","rule","static","rolling") and p in ("C","all"):
                    for test in (("noPLZL","2024","2025","2026") if p=="C" else ("noPLZL",)):
                        if test=="noPLZL":
                            dd = dates
                            subset = [q for q in cases if q["symbol"]!="PLZL"]
                        else:
                            dd = [d for d in dates if d.startswith(test)]
                            subset = [q for q in cases if dd[0]<=q["day"] and q["end"]<=dd[-1]]
                        a = account(market,subset,dd,config,tariff,True,planner=planner)
                        audit(k,a)
                        robustness.append(dict(period=p,tariff=tariff,model=name,test=test,**extended(a)))
            market.memo.clear()
        print(p,len(summary),len(details),len(verified),flush=True)
    result = dict(protocol=PROTOCOL,choice=CHOICE,accounts=summary,curves=curves,verified=verified,
                  details=details,groups=groups,reasons=reasons,stress=robustness)
    raw = encode(result)
    path = HOME/"portfolios.z"
    if not verify:
        save(path,zlib.compress(raw,3))
    if zlib.decompress(path.read_bytes())!=raw:
        raise ValueError("Иной портфель")
    print(digest(result),len(raw))


if __name__=="__main__":
    run("--verify" in sys.argv)
