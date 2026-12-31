"""H9. Локальный выпуск с контрольными суммами и воспроизводимыми таблицами."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from backtesting.adapt import MODELS
from market_data.m5_iss import THROUGH
from market_data.snapshots import digest,encode,checksum
from research.adapt_config import HOME,PROTOCOL,EXTRA
from research.adapt_audit import PORTFOLIOS,load,paired_methods
from research.adapt_study import CHOICE,MINUTE
from research.m1 import csv_bytes,save
from research.structure_study import benchmark
from research.target_publish import flat
from trend_models.adapt import FRAMES,STOPS,LABELS
from trend_models.structure import LABELS as OWNERS
from web.routers.adapt import FILES,RELEASE,edition,render

AUDIT = "e94e474db1e9b7a65508748194af111658c6b73fc03876f7f06fb04157dc61d7"
RESIDUAL = "0d549babe6aea3c9241decc37e9a1e6e8c008734a7b17b4d418d1fde177bd9e3"


def plans(record):
    fields = {k:v for k,v in record.items() if k not in ("fixed","rolling","levels","x")}
    for prefix in ("fixed","rolling","levels","x"):
        fields.update({prefix+"_"+k:v for k,v in record[prefix].items()})
    return fields


def condensed(c):
    fields = ("id","owner","side","symbol","day","signal","atr","levels","ref","threshold")
    short = {k:c[k] for k in fields}
    short.update({k:c["x"][k] for k in ("trend","adx","atrp","relative","strength","crisis")})
    short["fixed"] = c["fixed"]
    short["rolling"] = {k:c["rolling"][k] for k in ("stop","frame","last","n")}
    return short


def outcomes(examples):
    return [dict(id=q["id"],owner=q["owner"],side=q["side"],day=q["day"],symbol=q["symbol"],
            entry=q["entry"],px=q["px"],qty=q["qty"],strategy=k,sl=q["levels"][k.split("/")[0]],**v)
            for q in examples for k,v in zip(LABELS,q["outcomes"],strict=True)]


def publish():
    learning,minute,d = load()
    b = benchmark()
    a = json.loads((HOME/"audit.json").read_bytes())
    extra = json.loads((HOME/"residual.json").read_bytes())
    if (digest(a)!=AUDIT or digest(extra)!=RESIDUAL or extra["source"]!=CHOICE or a["source"]!=PORTFOLIOS
            or len(d["verified"])!=70 or extra["prefix"]!=1864):
        raise ValueError("Расчёты H9 изменены")
    for k in ("accounts","curves","reasons"):
        if set(d[k])&set(extra[k]):
            raise ValueError("Повтор счёта")
        d[k].update(extra[k])
    for key,x in d["accounts"].items():
        curve = d["curves"][key]
        if len(curve)!=len(b["dates"][key.split("/")[0]]) or x["nav"]!=curve[-1]:
            raise ValueError("Другая кривая "+key)
    cards = {q["id"]:q for q in learning["cards"]}
    for q in cards.values():
        for pick in (q["fixed"],q["rolling"]):
            if pick["cut"] and not pick["last"]<pick["cut"]<=q["day"]:
                raise ValueError("Нарушение даты обучения")
    tables = {
        "accounts.csv":[dict(account=k,**v) for k,v in d["accounts"].items()],
        "bench.csv":[dict(account=k,**v) for k,v in b["accounts"].items()],
        "stress.csv":d["stress"],"tests.csv":a["tests"],"plans.csv":list(map(plans,cards.values())),
        "excluded.csv":learning["excluded"],"alternatives.csv":outcomes(learning["examples"]),
        "pairs.csv":a["groups"],"blocks.csv":a["intervals"],"issuers.csv":a["drops"],
        "bridge.csv":a["bridge"],"filters.csv":minute["groups"],"fractal.csv":minute["steps"],
        "signals.csv":[{k:v for k,v in q.items() if k!="paths"} for q in minute["signals"]],
        "minute.csv":[dict(id=q["id"],method=m,**v) for q in minute["signals"] if q["entry"]
                      for m,v in q["paths"].items()],
        "groups.csv":d["groups"],
        "equity.csv":[dict(account=k,day=t,nav=v) for dataset in (d,b) for k,curve in dataset["curves"].items()
                for t,v in zip(b["dates"][k.split("/")[0]],curve,strict=True)]
    }
    for name,field in (("orders","decisions"),("positions","trades"),("stops","changes"),("balances","ledger")):
        tables[name+".csv"] = [dict(account=k,**v) for k,r in d["details"].items() for v in r[field]]
    if set(tables)!=set(FILES):
        raise ValueError("Не все таблицы")
    portfolio = {k.split("/")[-1]:z for k,z in d["details"].items()
                 if k.startswith("C/investor/both/") and k.split("/")[-1] in ("main","blend")}
    info = {q["id"]:dict(entry=q["entry"],price=q["px"],qty=q["qty"],
            selected=paired_methods(cards[q["id"]])["main"],results=[
            [r["pct"],r["r"],r["exit"],r["price"],r["reason"],r["moves"]] for r in q["outcomes"]])
            for q in learning["examples"]}
    results = {k:v[0] for k,v in {**MODELS,**EXTRA}.items()}
    samples = []
    for q in minute["signals"]:
        t = {k:q[k] for k in ("id","day","symbol","side","lag","breached","extreme_day","prior_day",
              "prior","extreme","trigger","sl","depth","volume","divergence","wave","wave_ratio","points",
              "selected","entry","price","qty","complete","status","rule")}
        t["results"] = {k:[v["pct"],v["r"],v["exit"],v["exit_px"]] for k,v in q["paths"].items()}
        samples.append(t)
    result = dict(version="adapt-1",through=THROUGH,protocol=PROTOCOL,admission=False,
        choice=CHOICE,minute=MINUTE,study=PORTFOLIOS,audit=AUDIT,extra=RESIDUAL,verified=d["verified"],
        results=results,models=list(results),owners=OWNERS,periods={str(k):v for k,v in FRAMES.items()},
        stops=STOPS,labels=LABELS,accounts=d["accounts"],dates=b["dates"],curves=d["curves"],
        bench=b["accounts"],benchmarks=b["labels"],passive=b["curves"],reasons=d["reasons"],
        cards=list(map(condensed,cards.values())),info=info,exclusions={q["id"]:q["reason"] for q in learning["excluded"]},
        signals=samples,filters=minute["groups"],portfolio=portfolio,stress=d["stress"],
        groups=a["groups"],blocks=a["intervals"],drops=a["drops"],tests=a["tests"],bridge=a["bridge"],
        sizes={k:len(rows) for k,rows in tables.items()})
    varied = {"signals.csv","minute.csv","fractal.csv","orders.csv","positions.csv"}
    raw = {k:(flat(rows) if k in varied else csv_bytes(rows)) for k,rows in tables.items()}
    result["files"] = {k:hashlib.sha256(b).hexdigest() for k,b in raw.items()}
    key = digest(result)
    target = RELEASE/key
    target.mkdir(parents=True,exist_ok=True)
    for name,body in raw.items():
        save(target/name,body)
    save(target/"report.json",encode(result))
    marker = RELEASE/("new-"+key)
    save(marker,key.encode("ascii"))
    marker.replace(RELEASE/"published")
    if edition()[1]!=key:
        raise ValueError("Не удалось воспроизвести выпуск")
    print(key,result["sizes"])


def export(folder):
    data,key = edition()
    folder.mkdir(parents=True,exist_ok=True)
    html = render(data,True)
    save(folder/"Investor_H9.html",html.encode("utf8"))
    path = folder/"H9_CSV.zip"
    with ZipFile(path,"w",compression=ZIP_DEFLATED) as z:
        for name in FILES:
            src = RELEASE/key/name
            if checksum(src)!=data["files"][name]:
                raise ValueError("Изменена таблица "+name)
            z.write(src,name)
    with ZipFile(path) as z:
        if z.testzip() or {name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}!=data["files"]:
            raise ValueError("Не совпал архив")
    print(key,len(html))


if __name__=="__main__":
    if len(sys.argv)==1:
        publish()
    else:
        export(Path(sys.argv[1]))
