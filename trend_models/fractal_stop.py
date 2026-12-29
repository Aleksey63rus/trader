"""Закрытые свечи. Знак означает сторону защищаемой позиции."""
from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal as D

from risk.sizing import grid


@dataclass(frozen=True)
class Pivot:
    side: int
    frame: int
    center: str
    known: str
    level: D
    previous: D | None
    prior_time: str | None
    zone: bool = False

    def stop(self, tick, pair):
        if pair and self.previous is None:
            return None
        level = self.level
        if pair and (self.previous - level) * self.side < 0:
            level = self.previous
        return grid(level, tick, up=self.side < 0) - self.side * tick


def turns(bars, size, in_zone=None):
    """Пары образованы только предшествующими точками той же стороны."""
    tail, last = deque(maxlen=5), {}
    for i, (ts, known, high, low) in enumerate(bars):
        if known <= ts or tail and (tail[-1][0] >= ts or tail[-1][1] > ts):
            raise ValueError("Перекрывающиеся свечи")
        if not high >= low > 0:
            raise ValueError("Некорректный диапазон")
        tail.append((ts, known, high, low))
        if len(tail) < 5:
            continue
        for side, field in ((1, 3), (-1, 2)):
            value = tail[2][field]
            if any((row[field]-value)*side <= 0 for j, row in enumerate(tail) if j != 2):
                continue
            price, stamp = last.get(side, (None, None))
            point = tail[2][0]
            level = D(str(value))
            last[side] = level, point
            zone = bool(in_zone and in_zone(i-2, side))
            yield Pivot(side, size, point, known, level, price, stamp, zone)


def organize(stream, main, close):
    """Событие вне основной сессии ждёт реальной сессии. Никакой подстановки цен."""
    out = defaultdict(list)
    for event in stream:
        d, tag = event.known[:10], event.known[11:16]
        i = bisect_left(main, d)
        if i < len(main) and main[i] == d and tag >= close(d):
            i += 1
        if i < len(main):
            out[main[i], event.side].append((tag if main[i] == d else "00:00", event))
    return out


def structure(stream, days):
    """Два последовательных повышения обоих краёв (+1) или снижения (−1)."""
    events = iter(stream)
    p = next(events, None)
    slopes, output = {}, {}
    for d in days:
        # Целиком закрытый день d, решение о выходе исполняется не раньше следующего.
        cutoff = (date.fromisoformat(d)+timedelta(days=1)).isoformat()+" 00:00"
        while p and p.known <= cutoff:
            if p.previous is not None:
                slopes[p.side] = (p.level > p.previous) - (p.level < p.previous)
            p = next(events, None)
        output[d] = slopes.get(1, 0) if slopes.get(1) == slopes.get(-1) else 0
    return output


def lift(p, price):
    if price is None or price <= 0 or (price-p.stop)*p.side <= 0:
        return False
    p.stop = price
    return True


def progress(p, tracker, bar, stepped):
    """Только после проверки действовавшего в этом интервале стопа."""
    side = p.side
    best = bar[2 if side > 0 else 3]
    if (best - float(tracker.best))*side <= 0:
        return False
    tracker.best = D(str(best))
    count = int(((tracker.best-tracker.price)*side) // tracker.risk)
    if count < 1:
        return False
    level = tracker.price + (count-1 if stepped else 0)*side*tracker.risk
    return lift(p, grid(level, p.tick, up=side < 0))
