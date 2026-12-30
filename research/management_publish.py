"""H6. Выгрузка данных только после сверки протокола, входов и повторного расчёта."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import encode, digest, checksum
from research.management_report import STUDY, HOME, WINDOWS, load
from research.m1 import save, csv_bytes
from research.target_publish import flat
from trend_models.adaptive_exit import align
from trend_models.management import LABELS, STATES, LIVE
from web.routers.management import FILES, RELEASE, render, edition

REPORT = "f6be0b8aa5ed3a13bb3652bb2ffb96d4dfb3a0c11beb36613dc40e849d122254"


def publish():
    data = load()
    result = json.loads((HOME/"report_v2.json").read_bytes())
    if digest(result)!=REPORT or result["study"]!=STUDY:
        raise ValueError("Изменился результат H6")
    tables = {k:[] for k in FILES}
    tables.update({"methods.csv":[dict(method=m,label=LABELS[m],**v,
                   **{k:x for k,x in result["checks"].get(m,{}).items() if k!="method"})
                  for m,v in result["results"].items()],
                  "phases.csv":result["progress"],"sensitivity.csv":result["changes"],
                  "windows.csv":result["groups"],"symbols.csv":result["dropped"]})
    dates = data["dates"]
    picklist = []
    for c in data["paths"]:
        common = {k:v for k,v in c.items() if k!="outcomes"}
        tables["signals.csv"].append(common)
        match = c["day"]>="2024-01-01"
        item = dict(common,options={})
        for m,q in c["outcomes"].items():
            base = dict(id=c["id"],method=m)
            outcome = {k:v for k,v in q.items() if k not in ("marks","events","protection","crossings")}
            tables["outcomes.csv"].append({**base,**outcome})
            shown = []
            for event in q.get("events",[]):
                proposal = event["proposed"]
                level = None if proposal is None else round(align(proposal,c["tick"],c["side"]),8)
                tighter = level is not None and (level-event["before"])*c["side"]>1e-8
                action = event["action"]
                if action=="перенос":
                    action = "предложен перенос" if tighter else "без изменения после округления"
                row = dict(event,action=action,rounded=level)
                tables["decisions.csv"].append({**base,**row})
                if action!="без изменения после округления":
                    shown.append(row)
            for stamp,level in q.get("protection",[]):
                tables["protection.csv"].append(dict(base,stamp=stamp,stop=round(level,8)))
            if match:
                short = {k:q[k] for k in ("r","net","exit","price","reason","mfe","mae","last","sl","days")}
                if m in LIVE:
                    short.update(marks=[round(n,2) for n in q["marks"]],events=shown,
                                 stops=q.get("protection",[[c["start"]+" 11:00",q["sl"]]]))
                item["options"][m] = short
        if match:
            picklist.append(item)
    calendars = {p:[d for d in dates if lo<=d<=hi] for p,(lo,hi) in WINDOWS.items()}
    curves = {}
    for key,p in data["portfolios"].items():
        period,tariff,side,method = key.split("/")
        tables["accounts.csv"].append(dict(period=period,tariff=tariff,side=side,method=method,
                                          **result["accounts"][key]))
        for table,name in (("orders","decisions"),("positions","trades"),("balances","ledger")):
            tables[table+".csv"].extend(dict(account=key,**r) for r in p[name])
        curves[key] = [round(x,2) for x in p["curve"]]
        tables["equity.csv"].extend(dict(account=key,day=d,capital=q)
            for d,q in zip(calendars[period],curves[key],strict=True))
    result.update(proof=REPORT,version="management-1",through=THROUGH,admission=False,
        labels=LABELS,states=STATES,live=LIVE,picks=picklist,dates=calendars,curves=curves,
        sizes={k:len(v) for k,v in tables.items()})
    raw = {k:(flat(rows) if k in ("outcomes.csv","methods.csv") else csv_bytes(rows)) for k,rows in tables.items()}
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
    save(folder/"Investor_H6.html",html.encode("utf8"))
    path = folder/"H6_CSV.zip"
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
