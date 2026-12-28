"""Ограничение до открытия и проверка по фактической минуте после него."""
from collections import deque
from datetime import date
from statistics import median

from market_data.m5_terms import conditions

METHODS = ("low", "median", "early")


def limits(rows, tag="10:00"):
    past = deque(maxlen=20)
    prior = None
    for row in rows:
        if not row["primary"]:
            continue
        day = date.fromisoformat(row["date"])
        if prior and (day - prior).days > 7:
            past.clear()
        lot, _ = conditions(row["symbol"], row["date"])
        before = sorted(past)
        forecast = dict(low=before[1] if len(before)==20 else None,
                        median=int(median(before)) if len(before)==20 else None,
                        early=int(row["pre_volume"]) if row["pre_volume"] else None)
        # Эта величина не участвует в лимитах текущей даты.
        volume = row["tape"]["openings"].get(tag,(None,None))[1]
        yield dict(symbol=row["symbol"], date=row["date"], lot=lot, actual=volume, **forecast)
        past.append(volume or 0)
        prior = day


def shares(volume, lot):
    return (volume or 0) // (lot*10) * lot


def method_check(rows, method):
    comparable = [r for r in rows if r["actual"]]
    samples = [r for r in comparable if shares(r[method],r["lot"]) > 0]
    excess = sum(shares(r[method],r["lot"])>shares(r["actual"],r["lot"]) for r in samples)
    return dict(available=len(samples), missing=len(rows)-len(comparable), exceeded=excess,
                coverage=round(100*len(samples)/len(rows),4) if rows else None,
                rate=round(100*excess/len(samples),4) if samples else None)


def report(rows):
    common = [r for r in rows if r["actual"] and all(shares(r[m],r["lot"]) for m in METHODS)]
    stats = {m:method_check(rows,m) for m in METHODS}
    low,base = stats["low"],stats["median"]
    passed = bool(low["available"] and base["available"] and low["coverage"]>=95
                  and low["rate"]<=12 and low["rate"]<base["rate"])
    return dict(days=len(rows), shared=len(common), passes=passed, metrics=stats,
                matched={m:method_check(common,m) for m in METHODS})
