"""H8. Возврат за фрактал на закрытии и гипотеза о пятой волне."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal as D
from itertools import groupby

from risk.sizing import grid
from trend_models.fractal_stop import turns


@dataclass(frozen=True)
class Candle:
    # start — начало периода, day — последний день, по окончании которого
    # можно пользоваться баром. Для недель это воскресенье, включая выходные.
    start: str
    day: str
    high: D
    low: D
    close: D


def bars(rows, frame, through):
    """Упорядоченный дневной ряд с реально состоявшимися сессиями."""
    if frame not in ("D", "W"):
        raise ValueError(frame)
    def interval(r):
        d = date.fromisoformat(r["date"])
        return d if frame=="D" else d-timedelta(days=d.weekday())
    previous = ""
    for start, chunk in groupby(rows, interval):
        period = list(chunk)
        for r in period:
            if r["date"]<=previous or not 0<r["low"]<=r["close"]<=r["high"]:
                raise ValueError("Неверный дневной интервал")
            previous = r["date"]
        end = start if frame=="D" else start+timedelta(days=6)
        if end.isoformat()<=through:
            yield Candle(start.isoformat(),end.isoformat(),D(str(max(r["high"] for r in period))),
                         D(str(min(r["low"] for r in period))),D(str(period[-1]["close"])))


def pivots(bars, frame):
    points = ((b.start+" 00:00", (date.fromisoformat(b.day)+timedelta(days=1)).isoformat()+" 00:00",
               b.high,b.low) for b in bars)
    return list(turns(points,24 if frame=="D" else 168))


def locks(pivots):
    out = defaultdict(list)
    for p in pivots:
        closed = date.fromisoformat(p.known[:10])-timedelta(days=1)
        out[closed.isoformat()].append(p)
    return out


def fifth(points, ref, extreme):
    """Условия геометрии импульса TE. Внутренние подволны не идентифицируются."""
    s = ref.side
    q = points[-5:]
    if len(q)<5 or q[3]!=ref or [x.side for x in q]!=[-s,s,-s,s,-s]:
        return False
    a,b,c,d,e = [x.level for x in q]
    if min((a-b)*s,(c-b)*s,(b-d)*s,(b-e)*s,(e-d)*s,(d-extreme)*s)<=0 or (a-c)*s<0:
        return False
    moves = abs(a-b)/a,abs(c-d)/c,abs(e-extreme)/e
    return moves[1]>=min(moves[0],moves[2])


def scan(bars, points):
    """Старый уровень должен быть известен ДО свечи пересечения.

    Экстремум 4 может подтвердиться на её закрытии. Дважды один и тот же
    пробитый фрактал не используем. При двойном фрактале порядок неизвестен.
    """
    prior, swings, locked = {}, [], locks(points)
    for bar in bars:
        tests = []
        for s,p in list(prior.items()):
            x = bar.low if s==1 else bar.high
            if (p.level-x)*s>0:
                del prior[s]
                if (bar.close-p.level)*s>0:
                    tests.append((p,x))
        events = locked.get(bar.day,[])
        if len(events)>1:
            swings.clear()
        for p in events:
            prior[p.side] = p
            if len(events)>1:
                continue
            if swings and swings[-1].side==p.side:
                if (p.level-swings[-1].level)*p.side<=0:
                    swings[-1] = p
            else:
                swings.append(p)
        if len(tests)>1:
            continue  # Свеча вернулась за обе границы, направление неизвестно.
        for ref,x in tests:
            wave = fifth(swings,ref,x)
            yield bar,ref,wave,swings[-5:] if wave else []


def levels(bar,side,tick):
    """Вход за дальний край свечи. Защита за проколом с буфером в два шага."""
    top,bottom = grid(bar.high,tick,up=True),grid(bar.low,tick)
    if side==1:
        return top+tick,bottom-2*tick
    if side==-1:
        return bottom-tick,top+2*tick
    raise ValueError("Неверная сторона")
