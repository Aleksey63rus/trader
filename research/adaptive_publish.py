"""H5-A. Читаемый набор решений, исходы всех методов и разложение эффекта на одном входе."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json
import sys
import numpy as np

from market_data.m5_iss import THROUGH
from market_data.snapshots import digest,encode,checksum
from research.m1 import save,csv_bytes
from research.adaptive_report import HOME,PROTOCOL,PATHS,load,label,assess,split,reserve,paired
from research.adaptive_data import FIELDS
from research.target_publish import flat
from trend_models.adaptive_exit import AdaptiveExitEngine,PAIRS,LIBRARY,CONTROL
from web.routers.adaptive import FILES,RELEASE,render,edition

RESULT="f6e3eaee923075f1167f4c4806b594b172f9d8194c95fe83d69752530729bd14"


def frozen_engine():
    train,_=split(load()["cases"],2024,2026)
    return AdaptiveExitEngine(train,FIELDS)


def attribution(test,decisions,cal):
    subset=reserve(test)
    configs=[[CONTROL]*len(test),[],[],[]]
    for p in decisions:
        stop,trail=PAIRS[p["hybrid"]]
        configs[1].append(PAIRS.index((stop,"even")))
        configs[2].append(PAIRS.index(("pct",trail)))
        configs[3].append(p["hybrid"])
    result=[]
    values=[]
    for name,ids in zip(("Контроль","Меняется только первый стоп","Меняется только сопровождение","Меняются оба"),configs):
        selected=[x["outcomes"][i] for x,i in zip(test,ids,strict=True)]
        stats,_=assess(test,selected,subset,cal)
        values.append(np.array([x["r"] for x in selected]))
        result.append(dict(name=name,**{k:stats[k] for k in ("mean_r","median_r","dd","total","profit_factor","win")}))
    a,b,c,d=values
    effects=np.column_stack([.5*((b-a)+(d-c)),.5*((c-a)+(d-b))])
    bounds,_,_=paired(test,effects)
    if not np.allclose(effects.sum(axis=1),d-a):
        raise ValueError("Разность не сходится")
    return result,bounds


def publish():
    data=load()
    result=json.loads((HOME/"results.json").read_bytes())
    if digest(result)!=RESULT or result["matrix"]!=PATHS or result["protocol"]!=PROTOCOL:
        raise ValueError("Отчёт изменён")
    cases=data["cases"]
    train,test=split(cases,2024,2026)
    tables={k:[] for k in FILES}
    choices=result["choices"]
    result["attribution"],result["components"]=attribution(test,choices,result["dates"])
    tables["components.csv"]=result["attribution"]
    tables["accounts.csv"]=[dict(key=k,**v) for k,v in result["stats"].items()]
    tables["walk.csv"]=result["wf"]
    tables["regime.csv"]=result["segments"]
    tables["effects.csv"]=result["next"]["groups"]
    tables["tickers.csv"]=result["symbols"]
    tables["equity.csv"]=[dict(day=d,**{m:a[i] for m,a in result["curves"].items()}) for i,d in enumerate(result["dates"])]
    by_id={x["id"]:x for x in cases}
    if len(by_id)!=len(cases) or len(test)!=len(choices):
        raise ValueError("Изменились входы")
    sample={}
    for t,p in zip(test,choices,strict=True):
        if t["id"]!=p["id"] or p["train_before"]>=p["signal"]:
            raise ValueError("Нет разделения по времени")
        pre={**t["x"],**{"level_"+k:v for k,v in t["levels"].items()}}
        row={k:v for k,v in p.items() if k!="plan"}
        tables["decisions.csv"].append({**row,**{"plan_"+k:v for k,v in p["plan"].items()}})
        p.update(features=pre,sector=t["sector"],comparison=[[
            q["r"],q["net"],q["sl"],q["exit"],q["reason"],q["price"],q["mfe"],q["mae"]
            ] for q in t["outcomes"]])
    for item in cases:
        tables["features.csv"].append(dict(id=item["id"],ticker=item["symbol"],day=item["day"],
            owner=item["owner"],sector_name=item["sector"],**item["x"],**{"level_"+k:v for k,v in item["levels"].items()}))
        for i,q in enumerate(item["outcomes"]):
            stop,trail=LIBRARY[i]
            tables["paths.csv"].append(dict(id=item["id"],entry=item["start"]+" 11:00",side=item["side"],
                open=item["px"],quantity=item["quantity"],method=i,initial=stop,trail=trail,
                **{k:v for k,v in q.items() if k!="marks"}))
        if item["id"] in ("RUAL/2020-09-09","YNDX/2022-02-17","T/2026-04-09","SBER/2017-07-10"):
            sample[item["id"]]=[item["start"],item["px"],item["quantity"],item["outcomes"][0]["exit"]]
    result["special"]=sample
    result["counts"]["cases_by_year"]=dict(Counter(t["day"][:4] for t in cases))
    result["counts"]["learn_until"]=train[-1]["end"]
    result["counts"]["all_long"]=sum(t["side"]>0 for t in cases)
    result["counts"]["all_symbols"]=len(set(t["symbol"] for t in cases))
    tables["methods.csv"]=[dict(key=i,initial=s,trail=t,title=label(i),selector=(s,t) in PAIRS)
                           for i,(s,t) in enumerate(LIBRARY)]
    raw={name:(flat(rows) if name=="accounts.csv" else csv_bytes(rows)) for name,rows in tables.items()}
    result.update(version="adaptive-1",admission=False,through=THROUGH,proof=RESULT,
        results=result.pop("stats"),files={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},
        sizes={k:len(v) for k,v in tables.items()})
    key=digest(result)
    root=RELEASE/key
    root.mkdir(parents=True,exist_ok=True)
    save(root/"report.json",encode(result))
    for name,body in raw.items():
        save(root/name,body)
    marker=RELEASE/("new-"+key)
    save(marker,key.encode())
    marker.replace(RELEASE/"published")
    print(key,result["sizes"],result["attribution"],result["components"])


def export(directory):
    report,key=edition()
    root=RELEASE/key
    directory.mkdir(exist_ok=True,parents=True)
    save(directory/"Adaptive_Exit.html",render(report,True).encode("utf8"))
    with ZipFile(directory/"Adaptive_CSV.zip","w",compression=ZIP_DEFLATED) as z:
        for name in FILES:
            if checksum(root/name)!=report["files"][name]:
                raise ValueError("Контрольная сумма "+name)
            z.write(root/name,name)
    with ZipFile(directory/"Adaptive_CSV.zip") as z:
        if z.testzip() or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=report["files"]:
            raise ValueError("Повреждён архив")
    print("OK",len(report["choices"]),len(report["results"]))


if __name__=="__main__":
    if len(sys.argv)==1:
        publish()
    else:
        export(Path(sys.argv[1]))
