"""PA-RU-1. Сетки до экстремума и уровни отложенного разворота."""
from dataclasses import dataclass
from decimal import Decimal as D

from analysis.fib_te import FibLevel, build_clusters, retracement_price
from trend_models.price_action import edge, features

RATIOS = (0.382, 0.5, 0.618, 0.786)


def zones(bars, e):
    """Срез заканчивается строго перед E, последняя свеча сеток E−1."""
    if e < 120 or e > len(bars):
        return []
    atr = float(sum(max(bars[i].high,bars[i-1].close) - min(bars[i].low,bars[i-1].close)
                    for i in range(e-14,e))/14)
    levels, seen = [], set()
    for n in (20,60,120):
        window = bars[e-n:e]
        low = min(window,key=lambda b:b.low)
        high = max(window,key=lambda b:b.high)
        identity = low.time+"/"+high.time
        if identity in seen or low.high == low.low == high.high:
            continue
        seen.add(identity)
        for ratio in RATIOS:
            price = retracement_price(float(low.low),float(high.high),ratio)
            inverse = retracement_price(float(high.high),float(low.low),ratio)
            for value in {price,inverse}:
                levels.append(FibLevel(str(value), identity, value))
    return [dict(low=c["low"]-atr/4, high=c["high"]+atr/4, pairs=c["measurements"],
                 levels=[x["price"] for x in c["levels"]], as_of=bars[e-1].time)
            for c in build_clusters(levels,atr/2)]


def match(bars, e, side):
    price = float(bars[e].low if side == 1 else bars[e].high)
    return next((z for z in zones(bars,e) if z["low"]<=price<=z["high"]),None)


def read(bars, t, ex):
    """Сигнал по доступному закрытию, без сведений о следующих ценах."""
    if t < 121:
        return None
    e, a, b = t-1, bars[t-1], bars[t]
    side = edge(bars,e)
    base = features(bars,t) if side else None
    inside = bool(side and a.high>b.high and a.low<b.low and b.span>0)
    start = bars[t-20:t]
    lo, hi = min(x.low for x in start), max(x.high for x in start)
    fail = 0
    if lo < b.close < hi:
        fail = int(b.low < lo) - int(b.high > hi)
    if not (base or inside or fail):
        return None
    zone = match(bars,e,side) if base else None
    return dict(day=b.time, e=a.time, side=side, pa=bool(base and base["pa"]),
                marks=base["support"] if base else [], simple=bool(base and base["simple"]),
                zone=zone, inside=inside, fail=fail, excluded=b.time in ex or a.time in ex,
                high=str(a.high),low=str(a.low), close=str(b.close))


@dataclass(frozen=True)
class Trigger:
    side: int
    source: str
    entry: D
    protection: D
    days: int = 0

    def advance(self, prior, today, sliding):
        entry, stop = self.entry, self.protection
        if sliding:
            if self.side>0:
                entry,stop = min(entry,prior.high), min(stop,today.low)
            else:
                entry,stop = max(entry,prior.low), max(stop,today.high)
        return Trigger(self.side,self.source,entry,stop,self.days+1)

    def prices(self, tick):
        from risk.sizing import grid
        return (grid(self.entry,tick,up=self.side<0)+self.side*tick,
                grid(self.protection,tick,up=self.side>0)-self.side*tick)


def crossing(bars, side, level, stop):
    """Первая подходящая минута. В спорной свече защита приоритетна."""
    for tag,_,h,l,_ in bars:
        if tag < "10:00":
            continue
        bad = D(str(l))<=stop if side>0 else D(str(h))>=stop
        fired = D(str(h))>=level if side>0 else D(str(l))<=level
        if bad:
            return ("ambiguous" if fired else "invalid"),tag
        if fired:
            return "hit", tag
    return "wait",None
