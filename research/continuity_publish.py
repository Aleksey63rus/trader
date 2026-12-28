"""Подготовка экрана и выгрузок М5 без доступа к будущим котировкам."""
from hashlib import sha256
import json
import sys

from market_data.continuity import splits
from market_data.snapshots import digest
from research.continuity import saved
from research.continuous_plan import HOME, BOOK, DATES, ledger, register, inputs, grid
from research.m1 import csv_bytes
from research.m678_publish import write_edition
from web.routers.continuity import FILES, render, load


def build():
    source,check,fingerprint=inputs()
    key,_=register(fingerprint)
    data=json.loads((HOME/key/"study.json").read_bytes())
    if (data["registration"]!=key or data["source"]!=fingerprint or data["ledger"]!=ledger.audit(BOOK)
            or data["admission"] or digest(data["comparison"])!=digest(check) or data["payouts"]!=source[2]):
        raise ValueError("Нет подтверждения истории")
    daily,orders,fills,summary,bridge=[],[],[],[],[]
    paths,examples={},[]
    for p in DATES:
        for t in grid(p):
            curve=saved(key,t)
            stats=data["results"][t.key]
            if digest(curve)!=stats["daily_proof"]:
                raise ValueError("Дневные состояния изменились")
            summary.append(dict(run=t.key,**stats))
            if t.variant in ("volume","wait20","wait60"):
                paths[t.key]=[float(r["equity"]) for r in curve]
                paths[p]=[r["day"] for r in curve]
            for r in curve:
                day=r["day"]
                if "2022-02-25"<day<"2022-03-24":
                    raise ValueError("Появилась оценка внутри паузы")
                item=dict(run=t.key,day=day,**{k:r.get(k) for k in ("equity","cash","due","income","shares","fees",
                          "friction","realized","unrealized","paused","status","peak","pending","attribution")})
                daily.append(item)
                if day in ("2022-02-25","2022-03-24"):
                    bridge.append(item)
                for e in r["events"]:
                    event=dict(run=t.key,day=day,time=e["time"],symbol=e["symbol"],kind=e["kind"])
                    if e["kind"] in ("buy","sell"):
                        fills.append(dict(**event,**{k:e.get(k) for k in ("model","source","price","quantity","fee",
                                     "amount","volume","remaining","reason","pnl","above","impossible")}))
                    else:
                        orders.append(dict(**event,details={k:v for k,v in e.items() if k not in event}))
    for e in fills:
        if e["remaining"] and e["run"].endswith("volume") and len(examples)<10:
            examples.append(e)
    if len(bridge)!=2*len(summary) or len(fills)!=sum(x["slices"] for x in summary):
        raise ValueError("Сверьте число дней и исполнений")
    raw=dict(daily=daily,orders=orders,summary=summary,broker=check,payouts=data["payouts"],bridge=bridge,fills=fills)
    files={name+".csv":csv_bytes(items) for name,items in raw.items()}
    if set(files)!=set(FILES) or not all(files.values()):
        raise ValueError("Неполная выгрузка")
    data.update(splits=splits(),paths=paths,examples=examples,bridge=[x for x in bridge if x["run"].endswith("/volume")],
                files={k:sha256(v).hexdigest() for k,v in files.items()},daily=len(daily),fills=len(fills),
                above=sum(x["beyond"] for x in summary),parts=sum(x["partial"] for x in summary),
                controlled=sum(x["slices"] for x in summary if not x["run"].endswith("legacy")))
    return data,files


if __name__=="__main__":
    write_edition(*build(),HOME,render,load,"--verify" in sys.argv)
