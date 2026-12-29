"""Проверка экстремумов VCP. Границы по минутам, целые внутренние блоки по 10 минут."""
from collections import defaultdict
from contextlib import ExitStack
import json
import sys
import zlib

from backtesting.continuity import Tape
from market_data.moex_hours import hours
from market_data.m5_iss import Archive,BOARD,valid,rows
from market_data.snapshots import digest,encode
from research.exit_data import HOME, NAMES, inputs, minute, full
from research.exit_moves import Minutes,summary
from research.exit_scale import original,scale
from research.m1 import save
from research.pa_moex_publish import trades

WIDE="57e9a0fe4070f682d44b02d5782bde6f1f4cc1b3f241c6275949f18c0a05b56e"


def read():
    folder=HOME/(HOME/"wide2").read_text()
    report=json.loads((folder/"study.json").read_bytes())
    if digest(report)!=WIDE or digest(json.loads((folder/"registration.json").read_bytes()))!=folder.name:
        raise ValueError("Не подтверждена тридцатка")
    return folder,report


def load(folder,k,stat):
    value=json.loads(zlib.decompress((folder/(digest(k)+".z")).read_bytes()))
    if digest(value)!=stat["proof"]:
        raise ValueError("Не совпала история VCP")
    return value["days"]


def blocks(a,s,start,end):
    out=[]
    while True:
        group=rows(a.get(BOARD+s+"/candles.json",interval=10,start=len(out),
                   **{"from":start,"till":end}),"candles")
        for x in group:
            if (not valid(x) or not start<=x["begin"][:10]<=end or
                out and x["begin"]<=out[-1]["begin"]):
                raise ValueError("Не подтверждена свеча 10 минут")
            out.append(x)
        if len(group)<500:
            return out


class Range:
    def __init__(self,local):
        self.local=local
        self.data={}

    def rows(self,s,d):
        return self.local.rows(s,d) if s in NAMES else self.data[s,d]

    def build(self,data,spans,fill,a):
        dayset=set(data["dates"])
        raw=defaultdict(dict)
        for i,(id,(s,first,last)) in enumerate(spans.items()):
            for x in blocks(a,s,first,last):
                d,tag=x["begin"][:10],x["begin"][11:16]
                if d in dayset:
                    h=hours(d,primary=True)
                    if h.contains(tag) and x["end"][11:16]<h.end:
                        raw[s,d][tag]=(tag,x["open"],x["high"],x["low"],int(x["volume"]))
            if i%75==0:
                print("Сделок",i,flush=True)
        detail=0
        for (s,d),part in raw.items():
            tags=fill.get((s,d),set())
            h=hours(d,primary=True)
            if tags and (min(tags)<"10:00" or max(tags)>="10:30"):
                ticks=full(a,s,d)
            else:
                if tags:
                    sub=minute(a,s,d,"10:00","10:30")
                    part={k:v for k,v in part.items() if not "10:00"<=k<"10:30"}
                    for r in sub:
                        if r[0]<"10:30":
                            part[r[0]]=r
                if h.end=="18:55":
                    part.pop("18:50",None)
                    for r in minute(a,s,d,"18:50","18:54"):
                        part[r[0]]=r
                ticks=[part[k] for k in sorted(part)]
            values=original(s,d,ticks)
            detail+=len(values)
            day=data["series"][s][d]
            if any(r[2]>day[1]+1e-7 or r[3]<day[2]-1e-7 for r in values):
                raise ValueError("Экстремум за пределами дня "+s+" "+d)
            self.data[s,d]=values
        print("Проверено",len(raw),detail,flush=True)


def run(download,verify):
    folder,rep=read()
    data=inputs()
    a=Archive(HOME/"iss",offline=not download)
    scale(data,a)
    spans,fill={},defaultdict(set)
    for k,x in rep["results"].items():
        for row in load(folder,k,x):
            d=row["day"]
            for event in row["events"]:
                s=event["symbol"]
                if s not in NAMES and event["kind"] in ("entry","exit"):
                    prev=spans.get(event["source"],(s,d,d))
                    spans[event["source"]]=(s,min(prev[1],d),max(prev[2],d))
                    fill[s,d].add(event["time"])
    records,unclosed={},[]
    with ExitStack() as stack:
        prices=Range(Tape(stack))
        prices.build(data,spans,fill,a)
        moves=Minutes(prices,data["dates"])
        for k,x in rep["results"].items():
            series=load(folder,k,x)
            marks=dict.fromkeys(data["series"],0)
            for r in series:
                for s in r["shares"]:
                    v=data["series"][s].get(r["day"])
                    if v:
                        marks[s]=v[3]
            items=trades(k,series,marks)
            records[k]=moves.all(items,series)
            unclosed.extend(dict(key=k,source=x["source"],qty=x["remaining"],mark=float(x["marked"]),
                                 net=float(x["pnl"])) for x in items if x["remaining"])
            if len(records[k])!=sum(not x["remaining"] for x in items):
                raise ValueError("Количество закрытых позиций "+k)
    value=dict(source=WIDE,proof=digest(a.requests),records=records,open=unclosed,
               stats={k:summary(v) for k,v in records.items()})
    path=HOME/"wide_moves.z"
    if not verify:
        save(path,zlib.compress(encode(value),level=2))
    if digest(json.loads(zlib.decompress(path.read_bytes())))!=digest(value):
        raise ValueError("Неверные движения тридцатки")
    print("OK",digest(value))


if __name__=="__main__":
    run("--download" in sys.argv,"--verify" in sys.argv)
