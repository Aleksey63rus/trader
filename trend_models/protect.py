"""H5. Причинные дневные признаки и защитные цены для обеих сторон сделки."""
from collections import deque
from dataclasses import dataclass
from decimal import Decimal as D

from risk.sizing import grid
from trend_models.price_action import features


@dataclass(frozen=True, slots=True)
class Snapshot:
    day: str
    atr: D | None
    trend: int
    floors: tuple
    ceilings: tuple
    pa: str | None


def snapshots(bars, blocked):
    """Одна непрерывная серия в единой шкале. Вершина становится известна на пятой свече."""
    ranges = deque(maxlen=14)
    levels = {1: [], -1: []}
    last, slope = {}, {}
    for i, b in enumerate(bars):
        if i:
            prev = bars[i-1]
            if prev.time >= b.time:
                raise ValueError("Нарушен порядок дневных свечей")
            ranges.append(max(b.high,prev.close)-min(b.low,prev.close))
        for side in (1,-1):
            edge = b.low if side>0 else b.high
            levels[side] = [(j,p) for j,p in levels[side] if i-j<60 and side*(edge-p)>0]
            if i<4:
                continue
            seq = [x.low if side>0 else x.high for x in bars[i-4:i+1]]
            p = seq[2]
            if any((x-p)*side<=0 for x in (seq[0],seq[1],seq[3],seq[4])):
                continue
            levels[side].append((i-2,p))
            if side in last:
                slope[side] = (p>last[side])-(p<last[side])
            last[side] = p
        trend = slope.get(1,0) if slope.get(1)==slope.get(-1) else 0
        note = features(bars,i) if i>=121 and b.time not in blocked and prev.time not in blocked else None
        pa = prev.time if note and note["side"]==1 and note["pa"] else None
        yield Snapshot(b.time, sum(ranges)/14 if len(ranges)==14 else None, trend,
                       tuple(p for _,p in levels[1]),tuple(p for _,p in levels[-1]),pa)


def objective(snapshot, entry, risk, side, tick):
    if side not in (-1,1) or min(entry,risk,tick)<=0:
        raise ValueError("Ошибка параметров цели")
    if not snapshot or not snapshot.atr or snapshot.atr<=0:
        return None,None,None
    multiple = 3+side*snapshot.trend
    span = max(risk, multiple*snapshot.atr)
    barriers = snapshot.ceilings if side>0 else snapshot.floors
    nearest = min((side*(p-entry) for p in barriers if side*(p-entry)>=risk),default=None)
    cap = entry+side*nearest if nearest is not None and nearest<span else None
    value = cap if cap is not None else entry+side*span
    price = grid(value,tick,up=side>0) if value>0 else None
    return price if price and price>0 else None,multiple,cap


def protected(price, best, risk, side, tick, giveback):
    """Прибыль только по цене. Округление защиты к внешнему краю."""
    if side not in (-1,1) or min(price,best,risk,tick)<=0 or not 0<=giveback<=100:
        raise ValueError("Ошибка параметров защиты")
    if (best-price)*side<risk:
        return None
    return grid(price+(best-price)*(100-giveback)/100,tick,up=side<0)


def confirmation(rule, pa, fractal):
    flags = {"again":True, "repa":pa, "refrac":fractal, "either":pa or fractal,
             "both":pa and fractal, "union":pa or fractal}
    return bool(flags[rule])
