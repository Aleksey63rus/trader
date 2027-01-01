"""H11. Разметка только на известных к этому времени экстремумах."""
from datetime import date, timedelta
from statistics import fmean, median
from types import SimpleNamespace

from trend_models.rotation import confirm, direction

FRAMES = ("w1", "d1", "h8", "h4")


def structure(nodes):
    return direction(nodes)[0] if len(nodes) >= 4 else None


def weekly(rows):
    """Пропустить первую пограничную неделю. Новая свеча видна в следующий понедельник."""
    active = None
    for day, high, low in rows:
        d = date.fromisoformat(day)
        monday = d - timedelta(days=d.weekday())
        if monday != active:
            if active is not None and active != first:
                yield (active + timedelta(days=7)).isoformat(), top, bottom
            if active is None:
                first = monday
            active, top, bottom = monday, high, low
        else:
            top, bottom = max(top, high), min(bottom, low)
    if active is not None and active != first:
        yield (active + timedelta(days=7)).isoformat(), top, bottom


def asof(rows, days):
    """Возвращает состояние и время последней доступной закрытой свечи."""
    nodes, bars = [], []
    feed = iter(rows)
    row = next(feed, None)
    known = None
    for day in days:
        while row and row[0][:10] <= day:
            if (known and row[0] <= known) or not row[1] >= row[2] > 0:
                raise ValueError("Ошибка ряда на " + day)
            known = row[0]
            bars.append(SimpleNamespace(high=row[1], low=row[2]))
            confirm(bars, len(bars)-1, nodes)
            row = next(feed, None)
        yield structure(nodes), known


def votes(row, side):
    signs = [row[k] for k in FRAMES]
    return signs.count(side), signs.count(-side)


def aligned(row, side):
    yes, no = votes(row, side)
    return yes >= 2 and yes > no


def distance_bases(bars, i):
    """Только закрытия до бара i, измеряющего пробой."""
    if i < 20:
        return None, None
    sizes = [float(q.high-q.low) for q in bars[i-20:i]]
    base = median(sizes)
    usable = [v for v in sizes if base/3 < v < 2*base]
    tr = [float(max(b.high, a.close)-min(b.low, a.close))
          for a, b in zip(bars[i-15:i-1], bars[i-14:i], strict=True)]
    return fmean(usable[-5:]) if len(usable) >= 5 else None, fmean(tr)


def state_rows(rows):
    """Уровни до и после закрытия. Ни один старый снимок не хранит ссылку на изменяемые узлы."""
    active, nodes, last = [], [], {}
    for i, bar in enumerate(rows):
        high, low, close = map(float, (bar.high, bar.low, bar.close))
        warning = []
        for side in (1, -1):
            q = last.get(-side)
            if q and side*bar.direction > 0:
                bound = q.high if side > 0 else q.low
                if side*(bar.close-bound) > 0 and side*(rows[i-1].close-bound) <= 0:
                    warning.append(side)
        if bar.direction:
            last[bar.direction] = bar
        alerts = []
        for sign in (1, -1):
            pivot = next((p for p in reversed(nodes) if p.sign == sign), None)
            if pivot and (close-pivot.value)*sign > 0 >= (float(rows[i-1].close)-pivot.value)*sign:
                alerts.append(sign)
        prior = tuple(nodes)
        point = confirm(rows, i, nodes)
        active = [p for p in active if i-p.index < 120 and
                  (high <= p.value if p.sign > 0 else low >= p.value)]
        if point:
            active.append(point)
        yield dict(day=bar.time, d1=structure(nodes), raw=prior, point=point,
                   ceiling=sorted({p.value for p in active if p.sign == 1}),
                   floor=sorted({p.value for p in active if p.sign == -1}, reverse=True),
                   warning=warning[0] if len(warning) == 1 else 0,
                   cross=alerts[0] if len(alerts) == 1 else 0,
                   top=next((p.value for p in reversed(nodes) if p.sign == 1), None),
                   bottom=next((p.value for p in reversed(nodes) if p.sign == -1), None))


def boundary(before, first, side):
    """Противоположный край из подтверждённых до прокола узлов."""
    return max((p.value for p in before if p.index > first and p.sign == side),
               key=lambda v: side*v, default=None)


def strength(bar, side):
    span = float(bar.high-bar.low)
    position = float(bar.close-bar.low)/span if span else .5
    return position if side > 0 else 1-position


def held(closes, level, side):
    return len(closes) == 2 and all((c-level)*side > 0 for c in closes)


def milestone(series, level, side, count):
    """Первая дата завершения заданного числа закрытий за границей. Для разбора после события."""
    run = 0
    for d, close in series:
        run = run+1 if (close-level)*side > 0 else 0
        if run == count:
            return d
    return None
