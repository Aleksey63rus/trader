"""Сборка перечня исполнений, дневной сверки и самостоятельной страницы."""
from datetime import datetime
from hashlib import sha256
import json
import sys
from uuid import uuid4

from market_data.snapshots import digest, encode, checksum
from research.m1 import csv_bytes, save
from research.m678 import saved
from research.m678_data import read, calendar
from research.m678_plan import BOOK, HOME, RANGES, register, grid, ledger
from risk.targets import Target, combine
from web.routers.multi import FILES, render, load


def examples():
    point = datetime(2026,12,25,10)
    votes = [Target("SBER",x,x,10,"Вход",point,None) for x in ("average","channel","momentum")]
    return [combine("SBER",held,votes+[votes[0]],point,{"Общий предел":8,"Сектор":sector})
            for held,sector in ((6,10),(8,10),(6,6))]


def build():
    source,_,_,extra,proof = read()
    key,_ = register(proof)
    report = json.loads((HOME/key/"study-v2.json").read_bytes())
    if (report["registration"]!=key or report["source"]!=proof or report["ledger"]!=ledger.audit(BOOK)
            or report["admission"] or report["te"]!=0):
        raise ValueError("Требуется сверка плана и доступности выпусков")
    sessions,counts = calendar(source,extra["tapes"])
    if report["hours"]!=counts:
        raise ValueError("Изменилось расписание")
    daily, trades, orders, summary = [],[],[],[]
    for p in RANGES:
        for t in grid(p):
            curve = saved(key,t)
            x = report["results"][t.key]
            if digest(curve)!=x["daily_proof"] or x["buys"]!=x["closed"]+x["open"]:
                raise ValueError("Неверная сверка позиций")
            summary.append(dict(run=t.key,**{k:v for k,v in x.items() if k!="paired"},
                                annual=x.get("paired",{}).get("annual_difference"),lower=x.get("paired",{}).get("lower")))
            for r in curve:
                daily.append(dict(run=t.key,**{k:r[k] for k in ("day","cash","due","equity","income","shares",
                                                              "attribution","fees","friction","paused","pending")}))
                for e in r["events"]:
                    item = dict(run=t.key,day=r["day"],**{k:e[k] for k in ("symbol","kind","reason","time")})
                    if e["kind"] in ("buy","sell"):
                        trades.append(dict(**item,**{k:e.get(k) for k in ("model","source","entry_source","quantity",
                                                                          "price","fee","amount","pnl","volume",
                                                                          "above","impossible")}))
                    else:
                        orders.append(dict(**item,details={k:v for k,v in e.items() if k not in item}))
    raw = dict(calendar=sessions,summary=summary,orders=orders,daily=daily,trades=trades,
               pairs=report["pairs"],context=report["context"],selection=report["selection"])
    files = {k+".csv":csv_bytes(rows) for k,rows in raw.items()}
    if set(files)!=set(FILES) or not all(files.values()) or len(trades)!=sum(s["fills"] for s in summary):
        raise ValueError("Неполная выгрузка")
    report.update(files={k:sha256(v).hexdigest() for k,v in files.items()},examples=examples(),
                  fills=len(trades),daily=len(daily),above=sum(t["above"] for t in trades),
                  impossible=sum(t["impossible"] for t in trades))
    return report,files


def write_edition(data,files,home,renderer,reader,verify=False):
    proof = digest(data)
    directory = home/proof
    html = renderer(data,True)
    edition = directory/digest(html)
    if verify:
        online,key = reader(home)
        if (key!=proof or renderer(online,True)!=html or (edition/"index.html").read_bytes()!=html.encode()
                or (directory/"edition").read_text("ascii")!=edition.name
                or any(checksum(directory/file)!=data["files"][file] for file in files)):
            raise ValueError("Не совпал выпуск")
    else:
        edition.mkdir(parents=True,exist_ok=True)
        save(directory/"report.json",encode(data))
        for name,blob in files.items():
            save(directory/name,blob)
        save(edition/"index.html",html.encode())
        for path,value in ((directory/"edition",edition.name),(home/"published",proof)):
            tmp = path.with_name(uuid4().hex+".tmp")
            save(tmp,value.encode("ascii"))
            tmp.replace(path)
    print(edition/"index.html",data.get("counts") or (data["fills"],data["daily"],data["above"]))


def publish(verify=False):
    write_edition(*build(),HOME,render,load,verify)


if __name__=="__main__":
    publish("--verify" in sys.argv)
