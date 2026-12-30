"""H6. Общие исполнения и отдельная серия с последовательным вложением средств."""
from collections import Counter
import json
from math import isclose
import sys
import zlib

from backtesting.management import account, prepare_path, simulate
from market_data.snapshots import digest, encode
from research import adaptive_report
from research.adaptive_data import FIELDS
from research.adaptive_study import split
from research.m1 import save
from research.management_data import HOME, PROTOCOL, INPUTS, inputs, panel
from trend_models.adaptive_exit import AdaptiveExitEngine, LIBRARY, PAIRS
from trend_models.management import LABELS, ORIGINAL

WINDOWS = {"all":("2017-02-01","2026-12-26"), "A":("2017-02-01","2020-12-31"),
           "B":("2021-01-01","2023-12-31"), "2022":("2022-01-01","2022-12-31"),
           "C":("2024-01-01","2026-12-26")}


def historical(data,source):
    earlier = adaptive_report.load()["cases"]
    train,test = split(earlier,2024,2026)
    estimator = AdaptiveExitEngine(train,FIELDS)
    trained = {c["id"]:PAIRS[estimator.choose(c["day"],c["x"])["hybrid"]][1] for c in test}
    out = []
    totals = Counter()
    index = source["index"]
    for c,ref in zip(data["cases"],earlier,strict=True):
        if any(value!=ref[k] for k,value in c.items()):
            raise ValueError("Другой вход H5-A")
        path = prepare_path(c,data["days"],data["streams"][c["symbol"]])
        outcomes = {}
        for method in LABELS:
            if method=="trained" and c["id"] not in trained:
                continue
            detail = method in ("combo","switch","guard","even")
            result = simulate(c,path,method,index,detail=detail,trained=trained.get(c["id"]))
            if method in ORIGINAL or method=="trained":
                code = method if method in ORIGINAL else trained[c["id"]]
                old = ref["outcomes"][LIBRARY.index(("pct",code))]
                if any(result[k]!=v for k,v in old.items()):
                    raise ValueError("Не воспроизведён H5-A "+c["id"]+" "+method)
            if (result["sl"]!=ref["outcomes"][0]["sl"] or not c["start"]+" 11:00"<result["exit"]
                    or result["exit"][:10]>c["end"] or len(result["marks"])!=result["days"]
                    or sum(r[1] for r in result["fills"])!=c["quantity"]
                    or not isclose(result["gross"]+result["rights"]-result["fee"]-result["borrow"],
                                   result["net"],abs_tol=.0001)):
                raise ValueError("Ошибка позиции "+c["id"])
            stops = result.get("protection",[])
            if any((b[1]-a[1])*c["side"] < -1e-8 or b[0]<a[0] for a,b in zip(stops,stops[1:])):
                raise ValueError("Ослабление защиты")
            totals[method]+=1
            outcomes[method] = result
        if c["id"] in trained:
            outcomes["trained"]["code"] = trained[c["id"]]
        fields = "id symbol day side owner start end px quantity issuer tick lot fee".split()
        out.append(dict({k:c[k] for k in fields},outcomes=outcomes))
    print("Входы",len(out),"исходы",sum(totals.values()),"модель",len(trained),flush=True)
    return out,trained


def accounts(data,source,trained):
    results = {}
    for period,(lower,upper) in WINDOWS.items():
        days = [d for d in data["days"] if lower<=d<=upper]
        signals = [c for c in data["cases"] if lower<=c["day"] and c["end"]<=upper]
        for tariff in ("investor","trader"):
            for side in (("both","long","short") if period in ("all","C") else ("both",)):
                group = [c for c in signals if side=="both" or c["side"]==(1 if side=="long" else -1)]
                for method in LABELS:
                    if method=="trained" and period!="C":
                        continue
                    keep = side=="both" and period in ("all","C")
                    key = "/".join((period,tariff,side,method))
                    result = account(group,days,data["streams"],source["index"],source["volumes"],
                                     method,tariff,trained=trained,keep=keep)
                    if keep:
                        money = sum(q["net"] for q in result["trades"])-result["monthly"]
                        if not isclose(money+100000,result["nav"],abs_tol=.006):
                            raise ValueError("Не сходится счёт "+key)
                    results[key] = result
        print(period,len(signals),len(results),flush=True)
    return results


def run(verify):
    data,source = panel(),inputs()
    paths,trained = historical(data,source)
    portfolios = accounts(data,source,trained)
    result = dict(protocol=PROTOCOL,inputs=INPUTS,paths=paths,portfolios=portfolios,
                  dates=[d for d in data["days"] if d>=WINDOWS["all"][0]])
    path = HOME/"study_v2.z"
    body = encode(result)
    if not verify:
        save(path,zlib.compress(body,2))
    if body!=zlib.decompress(path.read_bytes()):
        raise ValueError("Расхождение при повторении H6")
    print("OK",digest(result),len(portfolios))


if __name__=="__main__":
    run("--verify" in sys.argv)
