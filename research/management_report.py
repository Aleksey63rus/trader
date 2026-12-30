"""Проверка H6 на общих входах. Сопоставление с последовательным счётом отдельно."""
from collections import defaultdict
import json
import sys
import zlib
import numpy as np

from market_data.snapshots import digest, encode
from research.adaptive_report import paired, number, average, ratio
from research.adaptive_study import reserve
from research.management_data import PROTOCOL, HOME, INPUTS, check
from research.management_study import WINDOWS
from research.m1 import save
from trend_models.adaptive_exit import utility
from trend_models.management import LABELS, GATES, STATES

STUDY = "b81211f9786ab2b95cf2738e825d88298b338e812185fd06de7924c33e3eb60f"


def load():
    check()
    doc = json.loads(zlib.decompress((HOME/"study_v2.z").read_bytes()))
    if (digest(doc)!=STUDY or doc["protocol"]!=PROTOCOL or doc["inputs"]!=INPUTS
            or len({r["id"] for r in doc["paths"]})!=1509):
        raise ValueError("Другой выпуск H6")
    return doc


def cohort(paths,lower,upper):
    return [c for c in paths if lower<=c["day"] and c["end"]<=upper]


def summarize(cases,m):
    values = [c["outcomes"][m] for c in cases]
    r = np.array([q["r"] for q in values])
    gross = np.array([q["gross"]/(q["risk"]*c["quantity"]) for c,q in zip(cases,values)])
    mfe = np.array([x["mfe"] for x in values])
    net = np.array([q["net"] for q in values])
    cost = np.array([(q["fee"]+q["borrow"])/(c["quantity"]*q["risk"]) for c,q in zip(cases,values)])
    slip = np.array([4*c["tick"]/q["risk"] for c,q in zip(cases,values)])
    return dict(n=len(r),mean=average(r),median=number(np.median(r)),u=average(utility(r)),cost=average(r-cost),
        slip=average(r-slip),pf=ratio(sum(net[net>0]),-sum(net[net<0])),positive=int((net>0).sum()),
        win=number(100*np.mean(net>0)),days=average([x["days"] for x in values]),
        capture=ratio(gross.sum()*100,mfe.sum()),mfe=average(mfe),mae=average([x["mae"] for x in values]),
        min=number(r.min()),max=number(r.max()),q05=number(np.quantile(r,.05)),q95=number(np.quantile(r,.95)),
        early=sum(x["reason"] in ("Режим","Правило") for x in values),stops=sum(x["reason"]=="SL" for x in values),
        avg_cash=average(net),turns=sum(x["reason"]=="Сигнал" for x in values))


def differences(cases):
    methods = [m for m in LABELS if m!="even"]
    values = {m:np.array([c["outcomes"][m]["r"] for c in cases]) for m in LABELS}
    delta = np.column_stack([values[m]-values["even"] for m in methods])
    du = np.column_stack([utility(values[m])-utility(values["even"]) for m in methods])
    bands,chance,n = paired(cases,delta)
    secondary,_,_ = paired(cases,du)
    symbols = np.array([c["symbol"] for c in cases])
    dropped = []
    for i,(m,band,b) in enumerate(zip(methods,bands,secondary)):
        diff = delta[:,i]
        for s in sorted(set(symbols)):
            dropped.append(dict(method=m,symbol=s,n=int((symbols==s).sum()),without=average(diff[symbols!=s])))
        band.update(method=m,u_delta=b["delta"],u_lo=b["lo"],u_hi=b["hi"],u_holm=b["holm"],
                    better=int(sum(diff>0)),worse=int(sum(diff<0)),equal=int(sum(diff==0)),
                    no5=average(np.sort(diff)[:-5]),remove=min(x["without"] for x in dropped if x["method"]==m))
    return {v["method"]:v for v in bands},dropped,chance,n


def progression(cases):
    groups = defaultdict(list)
    for c in cases:
        ref = c["outcomes"]["even"]
        for item in ref["crossings"]:
            gate = item["gate"]
            if item["best"]+1e-8>=gate+1:
                continue
            groups[gate,item["state"]].append((ref["mfe"]+1e-6>=gate+1,ref["r"]))
    result = []
    for gate in GATES:
        for name in STATES:
            examples = groups[gate,name]
            hits = sum(x for x,_ in examples)
            result.append(dict(gate=gate,state=name,n=len(examples),hits=hits,pct=ratio(100*hits,len(examples)),
                            r=average([y for _,y in examples])))
    return result


def report(data):
    paths = data["paths"]
    test = cohort(paths,*WINDOWS["C"])
    if len(test)!=592:
        raise ValueError("Срез проверки")
    stats = {m:summarize(test,m) for m in LABELS}
    checks,dropped,chance,n = differences(test)
    groups = []
    for group,(lower,upper) in list(WINDOWS.items())+[
            (str(y),(str(y)+"-01-01",str(y)+"-12-31")) for y in range(2017,2027) if y!=2022]:
        selected = cohort(paths,lower,upper)
        for side in ("both","long","short"):
            part = [c for c in selected if side=="both" or c["side"]==(1 if side=="long" else -1)]
            if not part:
                continue
            for m in LABELS:
                if m in part[0]["outcomes"] and all(m in c["outcomes"] for c in part):
                    groups.append(dict(period=group,side=side,method=m,**summarize(part,m)))
    portfolios = {k:{a:v[a] for a in ("nav","dd","pct","accepted","rejected","closed","monthly")}
                  for k,v in data["portfolios"].items()}
    for m,check in checks.items():
        base = stats["even"]
        result = stats[m]
        def passed(tariff):
            q = portfolios["C/"+tariff+"/both/"+m]
            prev = portfolios["C/"+tariff+"/both/even"]
            return q["nav"]>prev["nav"] and q["dd"]<=prev["dd"]
        check.update(portfolio=all(passed(t) for t in ("investor","trader")),
             stress=result["cost"]>base["cost"] and result["slip"]>base["slip"])
        check["passed"] = (check["portfolio"] and check["stress"] and check["remove"]>0 and check["no5"]>0
                    and check["lo"]>0 and check["u_lo"]>0 and max(check["holm"],check["u_holm"])<.05)
    changes = []
    for a,b in (("guard","regime"),("combo","switch"),("combo","guard"),
                *((m,"switch") for m in ("skip05","skip1","skip2","skip3"))):
        d = np.array([c["outcomes"][a]["r"]-c["outcomes"][b]["r"] for c in test])
        changes.append(dict(method=a,base=b,better=int(sum(d>0)),worse=int(sum(d<0)),same=int(sum(d==0)),
                            delta=average(d),no5=average(np.sort(d)[:-5])))
    fixed = reserve(test)
    fixed_net = {m:round(sum(test[i]["outcomes"][m]["net"] for i in fixed),2) for m in LABELS}
    return dict(study=STUDY,protocol=PROTOCOL,results=stats,checks=checks,changes=changes,
                dropped=dropped,chance=chance,quarters=n,groups=groups,progress=progression(test),
                accounts=portfolios,reserved=len(fixed),fixed_net=fixed_net)


if __name__=="__main__":
    result = report(load())
    body = encode(result)
    file = HOME/"report_v2.json"
    if "--verify" not in sys.argv:
        save(file,body)
    if file.read_bytes()!=body:
        raise ValueError("Расхождение итогов")
    print(digest(result),result["fixed_net"],result["checks"]["combo"])
