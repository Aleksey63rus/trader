"""PA-1. Наблюдения на закрытых свечах. Входов, расчёта ранга и чтения будущего здесь нет."""
from dataclasses import dataclass
from decimal import Decimal
from statistics import median

VERSION = "PA-1"
GUIDE = "https://traderevolution.ru/guide-price-action"
NAMES = {
    "pin": "Пин-бар", "outside": "Внешний бар", "inside": "Внутренний бар",
    "double": "Двойной внутренний бар", "ppr": "PPR", "cppr": "CPPR",
    "rails": "Рельсы", "cover": "Перекрытие тел", "archer": "Лучник", "force": "Бар силы",
}
REVERSALS = ("pin", "ppr", "cppr", "outside", "rails", "cover")
WARMUP = 15


@dataclass(frozen=True)
class Candle:
    time: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal

    @property
    def span(self):
        return self.high - self.low

    @property
    def direction(self):
        return int(self.close > self.open) - int(self.close < self.open)

    @property
    def body(self):
        return min(self.open, self.close), max(self.open, self.close)


def candles(rows):
    """Метку закрытой свечи сохраняем без округления. Ошибочные строки не вырезаем."""
    bars = []
    for stamp, *prices in rows:
        if not stamp or (bars and str(stamp) <= bars[-1].time):
            raise ValueError("Нарушен порядок или повторилась свеча")
        o, h, l, c = (Decimal(str(x)) for x in prices)
        if not (all(v.is_finite() for v in (o, h, l, c)) and 0 < l <= min(o, c) <= max(o, c) <= h):
            raise ValueError(f"Некорректная свеча {stamp}")
        bars.append(Candle(str(stamp), o, h, l, c))
    return bars


@dataclass(frozen=True)
class Mark:
    code: str
    side: int  # +1 вверх, −1 вниз, 0 без направления
    start: int
    soft: bool = False  # желательное условие правого глаза не выполнено


def _inside(mother, child):
    return mother.low < child.low and child.high < mother.high


def _ppr(a, b, c):
    if not c.span:
        return 0
    if a.direction == b.direction == 1 and b.high > a.high and c.high <= b.high and c.close < b.low:
        return -1
    if a.direction == b.direction == -1 and b.low < a.low and c.low >= b.low and c.close > b.high:
        return 1
    return 0


def _rails(rows, i):
    b, c = rows[i-1], rows[i]
    if i < WARMUP or b.direction * c.direction != -1:
        return False
    if any(3 * abs(x.close - x.open) < 2 * x.span for x in (b, c)):
        return False
    gap = max(abs(b.high-c.high), abs(b.low-c.low), abs(b.open-c.close))
    return (10 * gap <= max(b.span, c.span)
            and min(b.span, c.span) >= median(x.span for x in rows[i-15:i-1]))


def _box(rows, i):
    """Ищем ближайшую подходящую материнскую свечу. Только бары левее пробоя."""
    top, bottom = rows[i-1].high, rows[i-1].low
    for j in range(i-2, -1, -1):
        base, close = rows[j], rows[i].close
        if bottom <= close <= top:
            break
        if j <= i-3 and base.low < bottom and base.high > top:
            if close > base.high or close < base.low:
                return Mark("cppr", 1 if close > base.high else -1, j)
        top, bottom = max(top, base.high), min(bottom, base.low)
    return None


def patterns(rows, i):
    if not 0 <= i < len(rows):
        raise IndexError(i)
    c = rows[i]
    if not c.span:
        return ()
    marks = []
    if (c.direction == 1 and c.close == c.high) or (c.direction == -1 and c.close == c.low):
        marks.append(Mark("force", c.direction, i))
    if i == 0:
        return tuple(marks)
    b = rows[i-1]
    if _inside(b, c):
        marks.append(Mark("inside", 0, i-1))
        if i >= 2 and _inside(rows[i-2], b):
            marks.append(Mark("double", 0, i-2))
        if i >= 3 and _ppr(*rows[i-3:i]):
            marks.append(Mark("archer", 0, i-3))
    if b.span and c.low < b.low and c.high > b.high:
        marks.append(Mark("outside", c.direction, i-1))
    if (b.direction and c.direction and c.body != b.body
            and c.body[0] <= b.body[0] and b.body[1] <= c.body[1]):
        marks.append(Mark("cover", c.direction, i-1))
    if _rails(rows, i):
        marks.append(Mark("rails", c.direction, i-1))
    if i >= 2:
        a = rows[i-2]
        turn = _ppr(a, b, c)
        if turn:
            marks.append(Mark("ppr", turn, i-2))
        mid = (b.high + b.low) / 2
        if (a.span and b.span and 3*(b.body[1]-b.low) <= b.span and b.close <= a.high <= mid
                and c.high <= b.high and c.close < b.low):
            marks.append(Mark("pin", -1, i-2, c.high > mid))
        if (a.span and b.span and 3*(b.high-b.body[0]) <= b.span and b.close >= a.low >= mid
                and c.low >= b.low and c.close > b.high):
            marks.append(Mark("pin", 1, i-2, c.low < mid))
    if i >= 3:
        box = _box(rows, i)
        if box:
            marks.append(box)
    return tuple(marks)


def edge(rows, e):
    """Сторона ожидаемого отката от нового десятисвечного экстремума."""
    if e < 10:
        return 0
    before = rows[e-10:e]
    top = rows[e].high > max(x.high for x in before)
    bottom = rows[e].low < min(x.low for x in before)
    return int(bottom) - int(top)


def features(rows, t, marks=None):
    """Решение на t. Дата самой вершины или дна E на одну свечу раньше."""
    e = t - 1
    if e < WARMUP or t >= len(rows):
        return None
    side = edge(rows, e)
    p, c = rows[e], rows[t]
    if not side or (c.high >= p.high if side < 0 else c.low <= p.low):
        return None
    first, last = (patterns(rows, e), patterns(rows, t)) if marks is None else (marks[e], marks[t])
    votes = [m for m in first + last if m.code in REVERSALS]
    supporting = list(dict.fromkeys(m.code for m in votes if m.side == side))
    opposing = list(dict.fromkeys(m.code for m in votes if m.side == -side))
    wait = any(m.code == "archer" for m in last)
    reversal = bool(supporting and not opposing and not wait)
    atr = sum(max(rows[i].high, rows[i-1].close) - min(rows[i].low, rows[i-1].close)
              for i in range(e-14, e)) / 14
    return dict(side=side, extreme=p.high if side < 0 else p.low, atr=atr, pa=reversal,
                support=supporting, oppose=opposing, wait=wait,
                simple=c.close < p.low if side < 0 else c.close > p.high)


def titles(marks):
    return [NAMES[m.code] + {1:" ↑", -1:" ↓", 0:" ↔"}[m.side] + (" *" if m.soft else "") for m in marks]
