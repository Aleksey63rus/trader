"""H4. Комплект данных для приёмки. Веб-приложение не читает рабочие базы котировок."""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import sys
from types import SimpleNamespace
import zlib

import pandas as pd

from analysis.market_periods import aggregate_hours
from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.targets import RULES,RETRY
from market_data.m5_iss import THROUGH
from market_data.snapshots import digest, encode,checksum
from research.exit_moves import Minutes
from research.fractal_hours import times
from research.fractal_study import pa_hours, pa_intraday_check, source, HOURS, HOME as H3
from research.m1 import csv_bytes, save
from research.target_report import HOME, STUDY, PROTOCOL, NAMES, read,stats_after
from research.target_study import VERSION,file
from research import fractal_publish
from web.routers.targets import RELEASE, FILES, load, render

DETAILS="81eae617179134a9799d49b8809febf505eed902e00559973c60d84588604b02"
REVIEW="48cdec6818f194eca651ea31fcc04d2bdac5ef4f1da13357dc7b9e00e5ad32f9"


def candles():
    raw=source()
    h=pa_hours.prepare(raw)
    if h["key"]!=HOURS:
        raise ValueError("Часы другого выпуска")
    pa_intraday_check.repair(h,raw)
    assets={}
    hours=defaultdict(list)
    for s in NAMES:
        daily=[[r["date"],*[r[k] for k in pa_hours.COLS[:4]]] for r in raw[0][s]
               if r["valid"] and r["date"]<=THROUGH]
        if len({x[0] for x in daily})!=len(daily) or daily!=sorted(daily):
            raise ValueError("Даты дневной свечи")
        data={"24":daily}
        rows=h["data"]["symbols"][s]["rows"]
        if s=="SBER":
            sessions=set(x[0] for x in daily)
            for ts,o,hi,lo,cl,vol in rows:
                d,t=ts[:10],ts[11:16]
                if d in sessions and times(d)[0]<=t<times(d)[1]:
                    hours[d].append((t,o,hi,lo,int(vol)))
        frame=pd.DataFrame(rows,columns=["ts",*pa_hours.COLS])
        frame["ts"]=pd.to_datetime(frame["ts"])
        for n in (2,4,8):
            grouped=aggregate_hours(frame,n,cutoff=pd.Timestamp("2026-12-27"))
            if grouped.bad_source_bars.any():
                raise ValueError("Плохие часы")
            data[str(n)]=[[str(r.Index)[:16],r.open,r.high,r.low,r.close,int(r.shortened),str(r.period_end)[:16]]
                          for r in grouped.itertuples()]
        assets[s+".json"]=data
    return assets,hours


def legacy(hours):
    db=json.loads((H3/"review"/REVIEW/"review.json").read_bytes())
    if digest(db)!=REVIEW:
        raise ValueError("Неподтверждённый старый журнал")
    groups={g["id"]:g for g in db["groups"]}
    logs_by=defaultdict(list)
    for x in fractal_publish.load("details.z",fractal_publish.DETAILS)["logs"]:
        if x["symbol"]=="SBER" and x["kind"]=="move":
            logs_by[x["key"],x["source"]].append(x)
    out=[]
    with ExitStack() as stack:
        days=sorted(db["daily"])
        minute=Minutes(Tape(stack),days)
        hourly=Minutes(SimpleNamespace(rows=lambda s,d:hours[d]),days)
        for r in db["rows"]:
            g=groups[r["id"][:4]]
            events=[]
            for f in r["fills"]:
                kind="entry" if f["action"] in ("Вход","Покупка") else "exit"
                events.append((f["time"],dict(day=f["time"][:10],time=f["time"][11:],kind=kind,
                      fee=f["fee"],price=f["price"],quantity=f["quantity"],stop=f["stop"],reason=f["action"])))
            item=dict(key=g["key"],source=r["id"],symbol="SBER",model=r["model"],side=r["side"],
                entry=r["entry"],last_fill=r["exit"],qty=r["qty"],remaining=0,reason=r["code"],pnl=r["net"],
                fees=r["fees"],borrow=r["borrow"],dividend=r["income"])
            meter=hourly if g["resolution"]=="1Ч" else minute
            x=meter.measure(item,events)
            if abs(x["gross"]-r["gross"])>.005:
                raise ValueError("Проверка архива SBER")
            del x["parts"]
            logs=[dict(kind="move",day=a["at"][:10],time=a["at"][11:],stop=a["price"],center=a["center"],
                    known=a["known"],trigger=a["trigger"]) for a in r["stops"][1:]]
            if g["family"]=="H3":
                for e in logs_by[g["key"],r["source"]]:
                    matching=[a for a in logs if (a["day"],a["time"],a["stop"])==
                              (e["day"],e["time"],float(e["stop"]))]
                    if len(matching)!=1:
                        raise ValueError("Нет соответствия со стопом H3")
                    matching[0].update(e)
            out.append(dict(x,log=logs,after=[],fills=[e for _,e in events],touch=r["touch"],
                entryWhy=r["entryWhy"],why=r["why"],signal=r["signal"],extra=r.get("extra")))
    return dict(rows=out,groups=db["groups"])


def flat(rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    return csv_bytes([{k:r.get(k) for k in keys} for r in rows])


def dispositions(root,results,fee,rule):
    if rule not in RETRY:
        return {}
    case=Test("all",fee,version=rule)
    raw=json.loads(zlib.decompress(file(root,case).read_bytes()))
    if digest(raw)!=results[case.key]["proof"]:
        raise ValueError("Счёт повторного входа изменён")
    events={}
    for d in raw["days"]:
        for e in d["events"]:
            if e["kind"]=="expired":
                events[e["source"]]="Истёк срок заявки"
            elif e["kind"]=="order":
                events[e["source"]]=e["reason"] if e["qty"]==0 else "Без исполнения"
            elif e["kind"]=="entry":
                events[e["source"]]="Исполнено"
    return events


def publish():
    archive,results,_=read()
    data=json.loads(zlib.decompress((HOME/"details.z").read_bytes()))
    if digest(data)!=DETAILS or data["study"]!=STUDY:
        raise ValueError("Неверный выпуск H4")
    assets,hours=candles()
    assets["legacy.json"]=legacy(hours)
    tables={k:[] for k in FILES}
    tables["accounts.csv"]=list(data["results"].values())
    tables["direct.csv"]=data["direct"]
    tables["residual.csv"]=data["remaining"]
    fixed=defaultdict(list)
    for row in data["direct"]:
        fixed[row["tariff"],row["model"]].append(row["delta"])
    direct={}
    for (f,m),values in fixed.items():
        direct[f+"-"+m]=dict(delta=round(sum(float(x) for x in values),2),count=len(values),
                up=sum(float(x)>0 for x in values),down=sum(float(x)<0 for x in values))
    for key,book in data["books"].items():
        _,fee,rule,*_=key.split("/")
        records=[]
        tables["balances.csv"].extend(dict(key=key,date=d,equity=q) for d,q in data["curves"][key])
        lookup={x["source"]:x for x in book}
        outcomes=dispositions(archive,results,fee,rule)
        data["stats"][key]["by_symbol"]={s:{n:stats_after([x for x in book if x["symbol"]==s and
            (not side or x["side"]==side)]) for n,side in (("both",0),("long",1),("short",-1))} for s in NAMES}
        for x in book:
            logs=x["log"]
            plans=[e for e in logs if e["kind"]=="plan"]
            base=dict(key=key,source=x["source"],symbol=x["symbol"],side=x["side"])
            brief={k:v for k,v in x.items() if k not in ("log","fills","parts","after")}
            tables["trades.csv"].append(dict(brief,SL1=x["fills"][0]["stop"],lastSL=x["fills"][-1]["stop"],
                targets=plans[-1]["levels"] if plans else [],SL=[e["stop"] for e in logs if e["kind"]=="move"]))
            for e in logs:
                if e["kind"]=="retry":
                    child=lookup.get(e["candidate"])
                    if e["candidate"]:
                        e["outcome"]=outcomes[e["candidate"]]
                        if bool(child)!=(e["outcome"]=="Исполнено"):
                            raise ValueError("Связь с последующим входом")
                    tables["retries.csv"].append(dict(key=key,**e,filled=bool(child),result=child["net"] if child else None))
                elif e["kind"]=="plan":
                    tables["orders.csv"].append(dict(key=key,**e))
                else:
                    tables["changes.csv"].append(dict(key=key,**e))
            tables["fills.csv"].extend(dict(**base,**e) for e in x["fills"])
            tables["after.csv"].extend(dict(**base,end=x["end"],exit=x["fills"][-1]["price"],**e) for e in x["after"])
            records.append(dict(brief,log=logs,fills=x["fills"],after=x["after"]))
        assets[fee+"-"+rule+".json"]=records
    sizes={k:len(v) for k,v in tables.items()}
    raw={k:flat(v) for k,v in tables.items()}
    report=dict(version=VERSION,protocol=PROTOCOL,through=THROUGH,admission=False,
        results=data["results"],stats=data["stats"],checks=data["checks"],gate=data["gate"],
        sizes=sizes,labels=list(RULES.items()),symbols=list(NAMES),direct=direct,proof=DETAILS,legacy=REVIEW,
        files={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},assets={k:digest(v) for k,v in assets.items()})
    root=RELEASE/digest(report)
    root.mkdir(parents=True,exist_ok=True)
    save(root/"report.json",encode(report))
    for k,v in assets.items():
        save(root/k,encode(v))
    for k,v in raw.items():
        save(root/k,v)
    marker=RELEASE/("new-"+root.name)
    save(marker,root.name.encode())
    marker.replace(RELEASE/"published")
    print(root.name,sizes)


def offline():
    report,key=load()
    root=RELEASE/key
    embedded={}
    for name,wanted in report["assets"].items():
        if checksum(root/name)!=wanted:
            raise ValueError(name)
        embedded[name]=json.loads((root/name).read_bytes())
    html=render(report,embedded)
    folder=root/digest(html)
    folder.mkdir(exist_ok=True)
    save(folder/"index.html",html.encode())
    print(folder/"index.html")


if __name__=="__main__":
    if "--offline" in sys.argv:
        offline()
    else:
        publish()
