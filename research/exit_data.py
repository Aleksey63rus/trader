"""Локальный архив для проверки VCP на исторических составах IMOEX."""
from datetime import date
from decimal import Decimal as D
from math import gcd
import sys

from market_data.m5_iss import Archive, BOARD, rows, valid
from market_data.moex_hours import hours
from market_data.snapshots import ROOT
from research.horizon_data import load
from research.horizon import PANEL_KEY, NAMES

HOME = ROOT/"data/research/exit_20261229"
SCALE = 10**8


def inputs():
    data,key=load()
    if key!=PANEL_KEY:
        raise ValueError("Изменился состав H1")
    return data


def candidates(data):
    days=data["dates"]
    for i,day in enumerate(days):
        if day<"2017-02-01":
            continue
        for s,item in sorted(data["panel"].get(day,{}).items()):
            if item["member"] and item["vcp"]:
                yield i,day,s,item["vcp"]


def overnight(a,b):
    return (date.fromisoformat(b)-date.fromisoformat(a)).days==1


def minute(archive,s,d,start,end):
    """Границы включены. Разбиение не требует дополнительной пустой страницы."""
    out=[]
    while True:
        first,last=d+" "+start+":00",d+" "+end+":00"
        block=rows(archive.get(BOARD+s+"/candles.json",interval=1,start=len(out),
                   **{"from":first,"till":last}),"candles")
        for x in block:
            t=x["begin"]
            if (not first<=t<=last or t[16:]!=":00" or x["end"][:16]!=t[:16]
                    or not valid(x) or int(x["volume"])!=x["volume"] or out and t[11:16]<=out[-1][0]):
                raise ValueError(f"Минута {s} {t}")
            out.append((t[11:16],x["open"],x["high"],x["low"],int(x["volume"])))
        if len(block)<500 or out[-1][0]==end:
            return out


def scope(data):
    days=data["dates"]
    for i,d,s,side in candidates(data):
        if s in NAMES or i+1>=len(days) or not overnight(d,days[i+1]):
            continue
        yield s,d,days[i+1],days[i+6] if i+6<len(days) else None


def prefetch():
    a=Archive(HOME/"iss")
    q=list(scope(inputs()))
    print(len(q),"кандидатов",flush=True)
    for mode in ("order","terms","close"):
        for j,(s,d,entry,finish) in enumerate(q):
            if mode=="order":
                minute(a,s,entry,"10:00","10:30")
            elif mode=="terms":
                minute(a,s,d,"10:00","16:59")
            elif finish:
                minute(a,s,finish,"10:00","10:59")
            if j%50==0:
                print(mode,j,len(a.requests),flush=True)
    print("OK",len(a.requests))


def full(a,s,d):
    h=hours(d,primary=True)
    return [r for r in minute(a,s,d,h.start,h.end) if h.contains(r[0])]


def crossings():
    data=inputs()
    days=data["dates"]
    a=Archive(HOME/"iss")
    for i,d,s,side in candidates(data):
        if s in NAMES or i+1>=len(days) or not overnight(d,days[i+1]):
            continue
        series=data["series"][s]
        stop=series[d][3]*(1-side*.04)
        for day in days[i+1:i+6]:
            if day in series and (series[day][2 if side>0 else 1]-stop)*side<=0:
                ticks=full(a,s,day)
                if any((r[3 if side>0 else 2]-stop)*side<=0 for r in ticks):
                    break
    print("Проверено касание",len(a.requests))


if __name__=="__main__":
    if "--download" in sys.argv:
        prefetch()
    if "--stops" in sys.argv:
        crossings()


def infer(ticks):
    """Только прошедшие минуты сигнала. Не считаем оценку официальным справочником."""
    if len(ticks)<30:
        return None
    sizes=[row[4] for row in ticks]
    units=[D(str(p))*SCALE for row in ticks for p in row[1:4]]
    if any(v!=int(v) for v in units):
        raise ValueError("Недостаточно знаков цены")
    tick=D(gcd(*(int(x) for x in units)))/SCALE
    return gcd(*sizes),tick


def compatible(ticks,lot,tick):
    return all(not (r[4]%lot) and all(not D(str(v))%tick for v in r[1:4]) for r in ticks)
