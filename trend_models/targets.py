"""Цели и выбор интервала сопровождения H4. На вход поступают только закрытые свечи."""
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal as D

from risk.sizing import grid


@dataclass(frozen=True)
class Swing:
    start: str
    end: str
    origin: D
    peak: D
    extreme: D

    def project(self, ratio):
        return self.origin+(self.peak-self.origin)*D(ratio)


def swings(stream, days, rows):
    """Для каждой стороны храним последнюю законченную ногу и достигнутый край."""
    points = iter(stream)
    point = next(points,None)
    pivots, active, result = {}, {}, {}
    for i, d in enumerate(days):
        for side, leg in list(active.items()):
            px = D(str(rows[d]["high" if side>0 else "low"]))
            if side*(px-leg.extreme)>0:
                active[side] = Swing(leg.start,leg.end,leg.origin,leg.peak,px)
        # У дневной точки время подтверждения 00:00 следующих суток после пятой свечи.
        cutoff = (date.fromisoformat(d)+timedelta(days=1)).isoformat()+" 00:00"
        while point and point.known<=cutoff:
            if i<2 or point.center[:10]>days[i-2]:
                raise ValueError("Фрактал раньше подтверждения")
            earlier = pivots.get(-point.side)
            side = -point.side
            if earlier and earlier.center<point.center and (point.level-earlier.level)*side>0:
                # Вторая и первая правые свечи уже закрыты и не выходят за вершину.
                active[side] = Swing(earlier.center[:10],point.center[:10],earlier.level,point.level,point.level)
            pivots[point.side] = point
            point = next(points,None)
        for side,leg in active.items():
            result[d,side] = leg
    return result


def tranche(quantity, lot):
    if quantity<=0 or lot<=0 or quantity%lot:
        raise ValueError("Некратный объём")
    n = quantity//lot
    return min((n*3+5)//10,(n-1)//2)*lot


def targets(rule, price, risk, qty, lot, tick, side, leg=None):
    """Доля в акциях, округление цены от точки входа."""
    if side not in (-1,1) or risk<=0 or tick<=0 or price<=0:
        raise ValueError("Некорректный риск или направление")
    if rule.startswith("fib"):
        if leg is None:
            return [], "Нет подтверждённой пары"
        projected = leg.project(D(rule[3:])/1000)
        if side*(projected-leg.extreme)<=0:
            return [], "Уровень уже пройден"
        if side*(projected-price)<=0:
            return [], "За ценой входа"
        goals = [(projected,qty)]
    elif rule.startswith("tp"):
        goals = [(price+side*int(rule[2:])*risk,qty)]
    else:
        part = tranche(qty,lot)
        if not part:
            return [], "Меньше трёх лотов"
        goals = [(price+side*n*risk,part) for n in (1,2)]
    lines = [(grid(px,tick,up=side>0),n) for px,n in goals if px>0]
    if len(lines)!=len(goals) or any(px<=0 or (px-price)*side<=0 for px,_ in lines):
        return [], "Нет допустимой цены"
    return lines,None


def interval(old, side, reached, trend, stale, reverse):
    if old==2 or reverse or trend==-side:
        return 2
    if reached>=1 and (stale>=3 or old==24 and trend!=side or old==4 and stale):
        return 4
    if reached>=2 and trend==side:
        return 24
    return 8
