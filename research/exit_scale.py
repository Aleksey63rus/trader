"""Исходные цены сделок и номиналы до изменения количества бумаг."""
from decimal import Decimal as D
import json
import sys

from market_data import continuity
from market_data.m5_iss import Archive, BOARD, rows
from research.exit_data import inputs, HOME, scope


def factors():
    continuity.splits()
    table=json.loads((continuity.HOME/"splits.json").read_bytes())["splits"]
    return {s:(d,D(after)/before) for d,s,before,after in table["data"] if "2017-02-01"<=d<="2026-12-26"}


FACTORS=factors()


def factor(s,d):
    return FACTORS[s][1] if s in FACTORS and d<FACTORS[s][0] else D(1)


def price(x,k):
    exact=D(str(x))*k
    result=exact.quantize(D(".00000001"))
    if abs(result-exact)>D("0.000000001"):
        raise ValueError("Неточная шкала цены")
    return result.normalize()


def scale(data,a):
    issues=[]
    for s,series in data["series"].items():
        for d,v in series.items():
            k=factor(s,d)
            if k!=1:
                v[:4]=[float(price(x,k)) for x in v[:4]]
            if d>="2017-02-01" and not v[2]*.99999<=v[5]/v[4]<=v[1]*1.00001:
                issues.append((s,d))
    proof=[]
    for s,d,_,_ in scope(data):
        k=factor(s,d)
        if k==1:
            continue
        items=rows(a.get("history/"+BOARD+s+".json",**{"from":d,"till":d}),"history")
        r,=[x for x in items if x["TRADINGSESSION"]==3]
        v=data["series"][s][d]
        if (r["SECID"]!=s or r["TRADEDATE"]!=d or r["BOARDID"]!="TQBR"
                or not v[2]<=r["CLOSE"]<=v[1]):
            raise ValueError("Не подтверждён масштаб "+s+d)
        proof.append(dict(symbol=s,day=d,factor=str(k),close=v[3],official=r["CLOSE"],
                          avg=v[5]/v[4],ref=a.requests[-1]["url"]))
    return proof,issues


def original(s,d,ticks):
    k=factor(s,d)
    return [(r[0],*[float(price(x,k)) for x in r[1:4]],r[4]) for r in ticks]


if __name__=="__main__":
    proof,issues=scale(inputs(),Archive(HOME/"iss",offline="--download" not in sys.argv))
    print("Проверка шкалы",len(proof),issues)
