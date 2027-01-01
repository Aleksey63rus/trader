"""H12. Первое достижение уровня в завершённом интервале, затем реакция."""
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from math import isfinite
from statistics import fmean

from market_data.moex_hours import hours

SIZES = (1, 5, 15, 60)


@lru_cache(maxsize=4096)
def slots(day):
    session = hours(day, primary=True)
    return tuple(h for h in range(10,18) if session and session.contains(f"{h}:00")
                 and session.contains(f"{h}:59"))


def clock(t):
    return f"{t//60:02}:{t%60:02}"


def check_bar(r):
    _,o,h,l,c,v = r
    return (all(isfinite(x) and x > 0 for x in (l,h,o,c,v)) and v == int(v)
            and l <= min(o,c) <= max(o,c) <= h)


def pack(rows):
    return (rows[0][1],max(r[2] for r in rows),min(r[3] for r in rows),
            rows[-1][4],sum(r[5] for r in rows))


def hourly_match(rows, reference):
    if not rows or not reference or not all(check_bar(r) for r in rows):
        return False
    if any(a[0] >= b[0] for a,b in zip(rows,rows[1:])):
        return False
    return all(abs(x-y)<1e-7 for x,y in zip(pack(rows),reference,strict=True))


def compress(minutes, size):
    if size not in SIZES:
        raise ValueError("Интервал H12")
    if size == 1:
        return {r[0]:r[1:] for r in minutes}
    return {t:pack(list(items)) for t,items in groupby(minutes,key=lambda r:r[0]//size*size)}


def first(bars, level, side, phase, same):
    """На возврате в день прокола нельзя взять утренний проход до прокола."""
    need = phase == "return" and same
    for t, (o, h, l, c, v) in bars.items():
        penetration = (l-level if side>0 else level-h)
        recovery = (h-level if side>0 else level-l)
        broken = need and penetration < 0
        if need and not broken:
            continue
        need = False
        if (phase == "return" and recovery>=0 or phase == "test" and penetration<=0
                or phase == "breach" and penetration<0):
            return dict(t=t, opening=o, high=h, low=l, close=c, volume=v, ambiguous=broken,
                        reaction=(c-level)*side>0, gap=not l<=level<=h)


def measure(event, phase, size, bars, reference, complete):
    d = event["breach"] if phase=="breach" else event["day"]
    r = dict(id=event["id"],symbol=event["symbol"],day=d,phase=phase,size=size,
             side=event["side"],level=event["level"],rvol=None,spike=False,
             status="Нет сверенного дня", n=0)
    if not complete or not bars:
        return r
    point = first(bars,event["level"],event["side"],phase,event.get("breach")==d)
    if not point:
        return dict(r,status="Нет прохода в окне")
    t = point.pop("t")
    prior = [q[t][-1] for q in reference if q and t in q]
    r.update(point, start=clock(t), known=clock(t+size), n=len(prior))
    if len(prior)!=20:
        return dict(r,status="Нет 20 интервалов")
    base = fmean(prior)
    ratio = point["volume"]/base
    r.update(status="Проверено",mean=base,rvol=ratio, spike=ratio>=2, extreme=ratio>=5)
    return r


def summarize(items):
    groups = defaultdict(list)
    for r in items:
        groups[r["phase"],r["size"]].append(r)
    result = []
    for (phase,size), rows in sorted(groups.items()):
        good = [r for r in rows if r["rvol"] is not None]
        result.append(dict(phase=phase,size=size,requested=len(rows),n=len(good),
            stocks=len({r["symbol"] for r in good}),spike=sum(r["spike"] for r in good),
            extreme=sum(r["extreme"] for r in good),
            response=sum(r["spike"] and r["reaction"] for r in good),
            ambiguous=sum(r["ambiguous"] for r in good),gap=sum(r["gap"] for r in good)))
    return result
