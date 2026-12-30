"""Протокол, библиотека исходов одного входа, раздельное обучение и проверки по годам."""
from math import isclose
import json
import sys
import zlib
import numpy as np

from backtesting.adaptive_exit import prepare_path,evaluate
from market_data.snapshots import digest,encode
from research.adaptive_data import HOME,PROTOCOL,DOC,FIELDS
from research.m1 import save
from trend_models.adaptive_exit import AdaptiveExitEngine,LIBRARY,CONTROL,utility

SOURCE="a5bbc00024fb0a94ecc5af5f78971e476eded7da147f1cdd601606c938e9cd33"


def matrix():
    panel=json.loads(zlib.decompress((HOME/"engine.z").read_bytes()))
    if (digest(DOC.read_text(encoding="utf8"))!=PROTOCOL or digest(panel)!=SOURCE
            or panel["registration"]!=digest(json.loads((HOME/"registration.json").read_bytes()))):
        raise ValueError("Изменение данных или плана H5-A")
    complete=[]
    rejected=[]
    for i,c in enumerate(panel["cases"]):
        if i%200==0:
            print(i,c["id"],flush=True)
        path=prepare_path(c,panel["days"],panel["streams"][c["symbol"]])
        results=[]
        for method in LIBRARY:
            trade=evaluate(c,path,*method)
            if not trade:
                rejected.append(dict(id=c["id"],method="/".join(method),observed=len(path)))
                break
            if (not c["start"]<=trade["exit"][:10]<=c["end"] or trade["exit"]<=c["start"]+" 11:00"
                    or not isclose(trade["net"],trade["marks"][-1],abs_tol=.00001)
                    or trade["risk"]*c["quantity"]>1000.01 or trade["days"]!=len(trade["marks"])):
                raise ValueError("Расхождение позиции "+c["id"])
            results.append(trade)
        else:
            benchmark=results[0]
            complete.append(dict(c,outcomes=results,r=[q["r"] for q in results],
                 aux=[benchmark["mfe"],benchmark["mae"],int(benchmark["reached"])]))
    if len(complete)+len(rejected)!=len(panel["cases"]) or len(set(x["id"] for x in complete))!=len(complete):
        raise ValueError("Неверная когорта")
    print("Готово",len(complete),len(LIBRARY),rejected[:3],flush=True)
    return dict(source=SOURCE,methods=LIBRARY,cases=complete,excluded=panel["excluded"],
                censored=rejected,days=[d for d in panel["days"] if "2017-02-01"<=d<="2026-12-26"])


def split(cases,year,last):
    train=[x for x in cases if x["end"]<f"{year}-01-01"]
    test=[x for x in cases if f"{year}-01-01"<=x["day"] and x["end"]<=f"{last}-12-31"]
    if not train or not test or train[-1]["end"]>=test[0]["day"]:
        raise ValueError("Нет разделения по времени")
    return train,test


def forecast(train,test,features=FIELDS,k=None):
    engine=AdaptiveExitEngine(train,features,k)
    champion=int(np.argmax(utility(np.array([x["r"] for x in train])).mean(axis=0)))
    out=[]
    for c in test:
        result=engine.choose(c["day"],c["x"])
        result.update(constant=CONTROL,trained=champion)
        out.append(result)
    return out


def reserve(cases):
    # Не используем дату фактического выхода и освобождение капитала для отбора.
    queue={}
    selected=[]
    for i,c in enumerate(cases):
        queue={s:d for s,d in queue.items() if d>=c["start"]}
        if len(queue)<3 and c["issuer"] not in queue:
            selected.append(i)
            queue[c["issuer"]]=c["end"]
    return selected


def run(verify=False):
    data=matrix()
    body=encode(data)
    path=HOME/"all_paths.z"
    if not verify:
        save(path,zlib.compress(body,2))
    if zlib.decompress(path.read_bytes())!=body:
        raise ValueError("Не совпали исходы")
    print("OK",len(data["cases"]),len(data["censored"]),digest(data))


if __name__=="__main__":
    run("--verify" in sys.argv)
