"""H7. Выпуск локальных таблиц, проверка соответствия отчёту и автономная страница."""
from dataclasses import asdict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
from pathlib import Path
import sys
import zlib
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from backtesting.selection import Simulation, account
from market_data.m5_iss import THROUGH
from market_data.snapshots import encode, digest, checksum
from research.m1 import save, csv_bytes
from research.management_data import inputs
from research.selection_data import HOME, candidates
from research.selection_forward import MODELS
from research.selection_report import load, STUDY
from research.selection_challenge import PROBE, probe
from research.selection_probe import EXTRA
from research.selection_study import annotate, summarize, WINDOWS
from research.target_publish import flat
from trend_models.selection import PLANS, STATES, OWNERS, EXITS, RANKS
from web.routers.selection import FILES, RELEASE, render, edition

REPORT = "c2b14edc229c42de5c1c300614aeff9c3f2ed6d06abc617fc2d5bb0dd10e0b7b"
CHALLENGE = "6ee4facda71e21641d611dc128d0193252a19b57c40a67eda21a464fb3fb94c0"


def extra_curves(d,tests):
    tape = candidates()
    cases = annotate(tape["cases"],d["prior"])
    sim = Simulation(tape["days"],tape["streams"],inputs()["index"])
    for row in tests:
        m,p,fee = row["method"],row["period"],row["tariff"]
        key = "/".join([p,fee,"both",m])
        d["accounts"][key] = {k:v for k,v in row.items() if k not in ("method","period","tariff","test")}
        if key not in d["curves"]:
            lo,hi = WINDOWS[p]
            group = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
            a = account(sim,group,d["dates"][p],EXTRA[m][1],fee)
            if summarize(a)!=d["accounts"][key]:
                raise ValueError("Изменился счёт "+key)
            d["curves"][key] = [round(v,2) for v in a["curve"]]


def verify_stop(trade,tick):
    """Независимая сверка записанного первого SL с ценой реального входа в модели."""
    price,step,level = (Decimal(str(x)) for x in (trade["price"],tick,trade["sl"]))
    long = trade["side"]==1
    target = price*(Decimal("0.96") if long else Decimal("1.04"))
    expected = (target/step).to_integral_value(rounding=ROUND_FLOOR if long else ROUND_CEILING)*step
    if trade["side"] not in (1,-1) or expected!=level:
        raise ValueError("Не совпал первый стоп "+trade["id"])


def publish():
    d = load()
    result = json.loads((HOME/"report.json").read_bytes())
    extra = probe()
    challenge = json.loads(zlib.decompress((HOME/"challenge.z").read_bytes()))
    if (digest(result)!=REPORT or result["study"]!=STUDY or digest(challenge)!=CHALLENGE
            or challenge["probe"]!=PROBE):
        raise ValueError("Изменился результат H7")
    d["curves"].update(challenge["curves"])
    d["detail"].update(challenge["detail"])
    extra_curves(d,[q for q in extra["rows"] if q["test"]=="post"])
    labels = {m:name for m,(name,_) in {**PLANS,**EXTRA}.items()}
    specs = {m:dict(label=name,extra=m in EXTRA,**asdict(plan))
             for m,(name,plan) in {**PLANS,**EXTRA}.items()}
    tables = {k:[] for k in FILES}
    tables.update({"queue.csv":d["proposals"],"regimes.csv":result["states"],
        "bridge.csv":[dict(account=k,**v) for k,v in d["bridge"].items()],
        "stress.csv":[q for q in extra["rows"] if q["test"]!="post"],
        "settlement.csv":extra["settlement"],"removed.csv":challenge["dropped"],
        "random.csv":challenge["noise"],"tests.csv":result["tests"]})
    ticks = {q["id"]:q["tick"] for q in d["proposals"]}
    for k,a in d["accounts"].items():
        period,fee,side,m = k.split("/")
        setup = dict(specs[m])
        setup["sector_limit"] = setup.pop("sector")
        tables["accounts.csv"].append(dict(account=k,period=period,tariff=fee,side=side,method=m,**setup,**a))
        for day,nav in zip(d["dates"][period],d["curves"][k],strict=True):
            tables["equity.csv"].append(dict(account=k,day=day,nav=nav))
        if k in d["detail"]:
            for trade in d["detail"][k]["trades"]:
                verify_stop(trade,ticks[trade["id"]])
            for file,f in (("orders","decisions"),("positions","trades"),("balances","ledger")):
                tables[file+".csv"].extend(dict(account=k,**t) for t in d["detail"][k][f])
    for p,group in result["competition"].items():
        for day,values in zip(group["days"],group["values"],strict=True):
            for m in RANKS:
                tables["choices.csv"].append(dict(period=p,day=day["day"],held=day["held"],slots=day["slots"],
                    offered=day["ids"],method=m,selected=day["chosen"][m],mean=values[m]))
        tables["paired.csv"].extend(dict(test="rank",period=p,side="both",**q) for q in group["stats"])
    tables["paired.csv"].extend(dict(test="exit",**q) for q in result["exits"])
    tables["paired.csv"].extend(dict(test="warning",**q) for q in result["warnings"])
    controls = {}
    for row in d["common"]:
        base = {k:v for k,v in row.items() if k!="outcomes"}
        for m,t in row["outcomes"].items():
            tables["outcomes.csv"].append(dict(base,method=m,**{k:v for k,v in t.items() if k!="events"}))
        controls[row["id"]] = row["outcomes"]["even"]["r"]
    for q in result["alerts"]:
        tables["alerts.csv"].append({k:v for k,v in q.items() if k!="events"})
        tables["events.csv"].extend(dict(id=q["id"],**e) for e in q["events"])
    focus = d["detail"]["C/investor/both/qualityIndex"]
    picks = [dict(q,r=controls.get(q["id"])) for q in d["proposals"] if q["day"]>="2024-01-01"]
    noise = {}
    for p in ("all","C"):
        values = [r["pct"] for r in challenge["noise"] if r["period"]==p]
        removed = [r for r in challenge["dropped"] if r["period"]==p]
        target = d["accounts"][p+"/investor/both/qualityIndex"]["pct"]
        noise[p] = dict(quantiles=list(np.quantile(values,[.025,.50,.975])),
                 above=sum(v>=target for v in values),n=len(removed),wins=sum(r["delta"]>0 for r in removed),
                 worst=min(removed,key=lambda r:r["delta"]))
    result.update(version="selection-1",through=THROUGH,admission=False,results=specs,labels=labels,proof=REPORT,
        accounts=d["accounts"],curves=d["curves"],dates=d["dates"],picks=picks,noise=noise,
        focus=dict(trades=focus["trades"],orders=focus["decisions"]),live=list(MODELS),
        owners=OWNERS,regimes=STATES,exitNames=EXITS,ranks=RANKS,sizes={k:len(v) for k,v in tables.items()})
    raw = {k:(flat(rows) if k=="paired.csv" else csv_bytes(rows)) for k,rows in tables.items()}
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
    save(folder/"Investor_H7.html",html.encode("utf8"))
    path = folder/"H7_CSV.zip"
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
