"""H7. Полные очереди и независимый контроль входов на принятой панели H6."""
from collections import Counter
from math import isclose
from statistics import fmean
import sys
import zlib

from backtesting.management import account as sequential
from backtesting.selection import Simulation, account
from market_data.snapshots import digest, encode
from research import management_report as h6
from research.m1 import save
from research.management_data import inputs
from research.selection_data import candidates, PROTOCOL, HOME, QUEUE
from trend_models.selection import EXITS, PLANS, LIVE, score, state, history

WINDOWS = h6.WINDOWS
IDENTITY = "id symbol day start end side owner issuer sector tick lot previous".split()


def annotate(cases,prior):
    years = {c["day"][:4] for c in cases}
    groups = {year:history(prior,year) for year in years}
    return [dict(c,scores=score(c["x"],c["owner"],groups[c["day"][:4]])) for c in cases]


def common(sim,lookup,old):
    out = []
    fields = "r net price exit reason days mfe mae sl last".split()
    for row in old["paths"]:
        k = row["id"]
        c = dict(lookup[k],px=row["px"],fee=row["fee"],quantity=row["quantity"])
        results = {}
        for name in EXITS:
            t = sim.trade(c,name,"investor")
            if (t["sl"]!=row["outcomes"]["even"]["sl"] or t["exit"][:10]>c["end"]
                    or name in ("even","regime") and any(t[f]!=row["outcomes"][name][f] for f in fields)):
                raise ValueError("Расхождение контроля "+k)
            results[name] = {f:t[f] for f in fields}
            if name=="wait":
                results[name]["events"] = t["events"]
        out.append(dict(id=k,day=c["day"],start=c["start"],end=c["end"],side=c["side"],
            state=c["scores"]["state"],owner=c["owner"],sector=c["sector"],px=c["px"],
            qty=c["quantity"],outcomes=results))
    return out


def summarize(a):
    book = a["trades"]
    net = sum(t["net"] for t in book)
    if (not isclose(net-a["monthly"]+100000,a["nav"],abs_tol=.006) or
            len(book)!=a["closed"] or len(book)!=a["accepted"]):
        raise ValueError("Не сверены результаты сделок")
    reasons = Counter(d["action"] for d in a["decisions"])
    fills = sum(bool(d["requested"]) for d in a["decisions"])
    return dict(nav=a["nav"],pct=a["pct"],dd=a["dd"],monthly=a["monthly"],n=len(book),
        candidates=len(a["decisions"]),sent=fills,miss=fills-len(book),busy=reasons["Все места заняты"],
        sector=reasons["Лимит отрасли"],issuer=reasons["Эмитент занят"],filtered=reasons["Фильтр"],
        lot=reasons["Бюджет или лот"],no_open=reasons["Нет открытия"],
        long=sum(t["side"]==1 for t in book),short=sum(t["side"]==-1 for t in book),
        buyers=round(sum(t["net"] for t in book if t["side"]==1),2),
        sellers=round(sum(t["net"] for t in book if t["side"]==-1),2),
        fee=round(sum(t["fee"] for t in book),2),borrow=round(sum(t["borrow"] for t in book),2),
        rights=round(sum(t["rights"] for t in book),2),wins=sum(t["net"]>0 for t in book),
        used=round(fmean(t["used"] for t in a["ledger"]),4),
        peak_sector=max(t["industry"] for t in a["ledger"]))


def run(verify):
    data = candidates()
    old = h6.load()
    signals = {c["id"]:c for c in data["cases"]}
    prior = [dict(id=q["id"],end=q["end"],state=state(signals[q["id"]]["x"]),owner=q["owner"],
                  side=q["side"],r=q["outcomes"]["even"]["r"]) for q in old["paths"]]
    cases = annotate(data["cases"],prior)
    lookup = {c["id"]:c for c in cases}
    sim = Simulation(data["days"],data["streams"],inputs()["index"])
    outcomes = common(sim,lookup,old)
    selected = {t["id"] for t in prior}
    print("Парные исходы",len(outcomes)*len(EXITS),flush=True)
    tables,curves,detail,dates,bridge = {},{},{},{},{}
    volumes = {c["id"]:c["previous"] for c in cases}
    for period,(lo,hi) in WINDOWS.items():
        days = dates[period] = [d for d in data["days"] if lo<=d<=hi]
        group = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
        matched = [c for c in group if c["id"] in selected]
        for tariff in ("investor","trader"):
            for side in (("both","long","short") if period in ("all","C") else ("both",)):
                window = [c for c in group if side=="both" or c["side"]==(1 if side=="long" else -1)]
                for m,(_,plan) in PLANS.items():
                    if side!="both" and m not in EXITS and m!="total":
                        continue
                    key = "/".join([period,tariff,side,m])
                    if side=="both" and m in ("even","regime"):
                        ref = old["portfolios"][key]
                        test = sequential(matched,days,data["streams"],sim.index,volumes,m,tariff,keep=True)
                        if any(test[f]!=ref[f] for f in ("curve","nav","accepted","dd","closed","monthly")):
                            raise ValueError("Расхождение H6 "+key)
                        same = account(sim,matched,days,plan,tariff,legacy_dates=True)
                        batch = account(sim,matched,days,plan,tariff)
                        changes = [y["id"] for x,y in zip(test["decisions"],batch["decisions"],strict=True)
                                   if x["qty"]!=y["qty"] or x["action"]!=y["action"]]
                        bridge[key] = dict(original=ref["pct"],dd=ref["dd"],n=ref["accepted"],
                                           same=same["pct"],pending=same["ledger"][-1]["due"],
                                           batch=batch["pct"],batch_dd=batch["dd"],batch_n=batch["accepted"],
                                           first=changes[0] if changes else "",changed=len(changes))
                    a = account(sim,window,days,plan,tariff)
                    tables[key] = summarize(a)
                    curves[key] = [round(x,2) for x in a["curve"]]
                    if side=="both" and (period=="C" or period=="all" and m in LIVE):
                        detail[key] = {f:a[f] for f in ("decisions","trades","ledger")}
        print(period,len(group),len(matched),len(tables),flush=True)
    proposals = [dict({k:c[k] for k in IDENTITY},**c["scores"]) for c in cases]
    result = dict(protocol=PROTOCOL,source=QUEUE,control=h6.STUDY,prior=prior,excluded=data["excluded"],
        accounts=tables,curves=curves,detail=detail,bridge=bridge,dates=dates,proposals=proposals,common=outcomes)
    path = HOME/"study.z"
    body = encode(result)
    if not verify:
        save(path,zlib.compress(body,2))
    if zlib.decompress(path.read_bytes())!=body:
        raise ValueError("Повтор H7 отличается")
    print(digest(result),len(tables),len(detail))


if __name__=="__main__":
    run("--verify" in sys.argv)
