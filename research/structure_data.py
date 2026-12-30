"""H8. Расширение исходной очереди без изменения срезов H7."""
from collections import defaultdict
from math import log
from statistics import fmean
import json
import zlib

from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT,digest,encode
from research import fractal_publish
from research.adaptive_data import context
from research.exit_scale import factor
from research.exit_wide import ISSUER,SECTOR
from research.fractal_hours import prepare,times
from research.management_data import inputs
from research.m1 import save
from research.protect_wide import setup
from research.selection_data import candidates, QUEUE
from risk.shorts import allowed,fraction

HOME = ROOT/"data/research/structure_20261230"


def sweep(history,side):
    """Предыдущий локальный экстремум должен быть подтверждён ДО пробоя."""
    col = 2 if side==1 else 1
    values = [side*r[col] for r in history]
    for i in range(len(values)-4,max(1,len(values)-22),-1):
        a = values[i]
        if a>=min(values[i-2:i]+values[i+1:i+3]):
            continue
        if (min(values[i+1:-1])>=a and values[-1]<a<side*history[-1][3]
                and side*history[-2][3]>a):
            return i
        break
    return None


def build():
    reference = candidates()
    index = inputs()["index"]
    data,tape,_ = prepare()
    v = setup(data,tape)
    old = fractal_publish.load("wide.z",fractal_publish.WIDE)
    if digest(plain(v.orders))!=old["orders"] or tape.proof!=old["proof"]:
        raise ValueError("Изменились сигналы или часы")
    days = data["dates"]
    if days!=reference["days"]:
        raise ValueError("Другой календарь")
    rights = defaultdict(float)
    for d,items in v.rights.items():
        for pay in items.values():
            rights[pay.symbol,d] += float(pay.per_share)
    streams = defaultdict(dict)
    extra,market,groups = [],{},{}
    for j,d in enumerate(days):
        if d<"2017-02-01" or d>"2026-12-26":
            continue
        prev = days[j-1]
        hist = days[j-60:j+1]
        cross = {}
        for s,series in data["series"].items():
            a = series.get(d)
            snap = v.context.get((s,d))
            if not a or not snap:
                continue
            pivots = {}
            for frame in (4,8):
                pivots[str(frame)] = [[side,tag,event.known,float(event.level),event.center]
                    for side in (-1,1) for tag,event in v.levels[s,frame].get((d,side),())
                    if event.center[:10]>=v.segments[s].get(d,d)
                    and factor(s,event.center[:10])==factor(s,d)]
            last = series.get(prev)
            rate = float(fraction(prev,d))*.14
            m = log(index[d]/index[hist[-20]]) if index.get(d) and index.get(hist[-20]) else 0
            scale = float(factor(s,d))
            row = dict(bars=tape.rows(s,d),high=a[1],low=a[2],close=a[3],open=a[0],
                prior=last[3] if last else None,trend=snap.trend,atr=float(snap.atr or 0),
                pivots=[],events=pivots,market=m,exits=v.orders.get(d,{}).get(s,{}).get("exits",[]),
                member=v.member(s,d),factor=scale,borrow=rate,rights=rights[s,d],cover=int(times(d)[1][:2])-1,
                terms=tape.terms.get((s,d)),volume=tape.volumes.get((s,d),0))
            streams[s][d] = row
            if not v.eligible(s,d) or any(
                not index.get(q) or q not in series or v.segments[s].get(q)!=v.segments[s].get(d)
                or float(factor(s,q))!=scale for q in hist):
                continue
            bars = [series[q] for q in hist]
            cross[s] = (log(a[3]/bars[-21][3]),int(a[3]>fmean(x[3] for x in bars[-20:])))
            if j+41>=len(days) or days[j+41]>"2026-12-26" or (s,d) in v.blocked:
                continue
            start = days[j+1]
            if (not v.member(s,start) or not tape.terms.get((s,start)) or factor(s,d)!=factor(s,start)):
                continue
            hits = [(side,sweep(bars,side)) for side in (1,-1)]
            hits = [(side,i) for side,i in hits if i is not None]
            if len(hits)!=1:
                continue
            side,i = hits[0]
            if side<0 and not allowed(start,"10:00"):
                continue
            lot,tick = tape.terms[s,start]
            x,l = context(series,hist,index,side,"sweep",snap,s)
            extra.append(dict(id=s+"/"+d+"/FB",day=d,symbol=s,start=start,end=days[j+41],side=side,
                owner="sweep",issuer=ISSUER.get(s,s),sector=SECTOR.get(s,"other"),levels=l,x=x,
                threshold=a[1 if side>0 else 2],ref_day=hist[i],ref=bars[i][2 if side>0 else 1],
                previous=tape.volumes.get((s,start),0),lot=int(lot),tick=float(tick)))
        market[d] = dict(n=len(cross),breadth=fmean(x[1] for x in cross.values()) if cross else .5)
        groups[d] = {}
        for s in cross:
            peers = [r[0] for t,r in cross.items() if t!=s and t in SECTOR and s in SECTOR
                     and SECTOR[t]==SECTOR[s]]
            groups[d][s] = [len(peers),fmean(peers)-log(index[d]/index[hist[-21]]) if peers else 0.]
    print("Свечи",len(streams),"новые",len(extra),flush=True)
    result = plain(dict(streams=dict(streams),market=market,groups=groups,extra=extra,queue=QUEUE))
    for s,stream in reference["streams"].items():
        for d,r in stream.items():
            fresh = result["streams"][s][d]
            if any(fresh[k]!=r[k] for k in r if k in fresh and k!="pivots"):
                raise ValueError("Не совпали часы H7 "+s+d)
    HOME.mkdir(parents=True,exist_ok=True)
    save(HOME/"features.z",zlib.compress(encode(result),2))
    print(digest(result),len(extra),sum(len(v) for v in streams.values()),flush=True)


if __name__=="__main__":
    build()


FEATURES = "ac635b50b7965d085b5ba26a184f9da1be2aad632216a9e218ddc6be8c0dbd9e"
PROTOCOL = "fbaf3147477bc678fdc7fb517f0c7b2c3c1212882164e8a8a1081ff49ca350fa"


def check():
    if digest((ROOT/"docs/STRUCTURE_PROTOCOL.md").read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Изменён протокол H8")


def dataset():
    check()
    data = json.loads(zlib.decompress((HOME/"features.z").read_bytes()))
    if digest(data)!=FEATURES or data["queue"]!=QUEUE:
        raise ValueError("Изменилась панель H8")
    ref = candidates()
    data.update(cases=ref["cases"],days=ref["days"])
    return data
