"""Показатели по всем закрытиям, включая дни без сделок."""
from __future__ import annotations

from datetime import date
from decimal import Decimal as D
import json
import math
import random
from statistics import mean, stdev

from market_data.snapshots import digest

BLOCK = 20
DRAWS = 10000
SEED = 20261228


def plain(obj):
    return json.loads(json.dumps(obj,default=str,ensure_ascii=False,allow_nan=False))


def rounding(x):
    return round(float(x),6)


def returns(curve):
    return [float(y["equity"] / x["equity"] - 1) for x,y in zip(curve,curve[1:])]


def elapsed(curve):
    return (date.fromisoformat(curve[-1]["day"])-date.fromisoformat(curve[0]["day"])).days


def drawdown(curve):
    high, peak = curve[0]["equity"],0
    worst, at, since = D(0),0,0
    for i,row in enumerate(curve):
        if row["equity"] >= high:
            high,peak = row["equity"],i
        decline = (high-row["equity"])/high
        if decline > worst:
            worst,at,since = decline,i,peak
    recovered = next((r["day"] for r in curve[at+1:] if r["equity"]>=curve[since]["equity"]),None)
    return dict(drawdown_pct=rounding(worst*100),peak=curve[since]["day"] if worst else None,
                trough=curve[at]["day"] if worst else None,recovery=recovered if worst else None)


def outcomes(curve):
    completed, partial = [], {}
    for row in curve:
        # Один выход может исполниться частями в разные минуты одного дня.
        # Дневной остаток известен только после последней части.
        sold = {}
        for e in row["events"]:
            if e["kind"] != "sell":
                continue
            symbol = e["symbol"]
            partial[symbol] = partial.get(symbol,D(0)) + e["pnl"]
            sold[symbol] = None
        for symbol in sold:
            if symbol not in row["shares"]:
                completed.append(partial.pop(symbol))
    return completed


def metrics(curve, capital):
    last = curve[-1]
    changes = returns(curve)
    elapsed_days = elapsed(curve)
    freq = len(changes)*365.25/elapsed_days
    sd = stdev(changes) if len(changes)>1 else 0
    events = [e for row in curve for e in row["events"]]
    fills = [e for e in events if e["kind"] in ("buy","sell")]
    trades = outcomes(curve)
    missed = sum(e["kind"] in ("blocked","expired") for e in events)
    purchased = sum(e["kind"]=="buy" for e in events)
    turnover = sum(e["price"]*e["quantity"] for e in fills)
    return dict(final=rounding(last["equity"]),net_pct=rounding((last["equity"]/capital-1)*100),
                **drawdown(curve),volatility_pct=rounding(sd*math.sqrt(freq)*100),
                sharpe=rounding(mean(changes)/sd*math.sqrt(freq)) if sd else None,
                fees=rounding(last["fees"]),friction=rounding(last["friction"]),
                turnover_pct=rounding(turnover*100/capital),
                exposure_pct=rounding(sum(bool(r["shares"]) for r in curve)*100/len(curve)),
                closed=len(trades),average=rounding(mean(trades)) if trades else None,
                missed=missed,missed_pct=rounding(missed*100/(purchased+missed)) if missed+purchased else None,
                blocked=sum(e["kind"]=="blocked" for e in events),expired=sum(e["kind"]=="expired" for e in events),
                buys=purchased,open=len(last["shares"]),pending=last["pending"],
                realized=rounding(last["realized"]),unrealized=rounding(last["unrealized"]),
                cash=rounding(last["cash"]),due=rounding(last["due"]),
                first_period=period_change(curve,capital,"2026-09-30",False),
                second_period=period_change(curve,capital,"2026-09-30",True),
                daily_proof=digest(plain(curve)))


def period_change(curve,capital,boundary,second):
    prior = [row["equity"] for row in curve if row["day"]<=boundary]
    if not prior:
        return None
    before,after = (prior[-1],curve[-1]["equity"]) if second else (capital,prior[-1])
    return rounding((after/before - 1)*100)


def paired(curve, passive, tests, *, draws=DRAWS):
    """Круговые парные блоки. Пересчитываем разность сложных годовых темпов."""
    if [r["day"] for r in curve] != [r["day"] for r in passive]:
        raise ValueError("Для сравнения нужны одни даты")
    a, b = returns(curve), returns(passive)
    n = len(a)
    if not n or tests < 1 or draws < 1:
        raise ValueError("Слишком короткая история или не задано число сравнений")
    years = elapsed(curve)/365.25
    def diff(x,y):
        return 100*(math.exp(x/years)-math.exp(y/years))
    def sums(series):
        out = [0.]
        for x in series*2:
            out.append(out[-1]+math.log1p(x))
        return out
    left,right = sums(a),sums(b)
    result = dict(blocks=n//BLOCK,observations=n,annual_difference=rounding(diff(left[n],right[n])),
                  lower=None,tests=tests)
    if n < 2*BLOCK:
        return result
    rng = random.Random(SEED)
    shifts = []
    for _ in range(draws):
        x = y = 0.
        for offset in range(0,n,BLOCK):
            i = rng.randrange(n)
            j = i+min(BLOCK,n-offset)
            x += left[j]-left[i]
            y += right[j]-right[i]
        shifts.append(diff(x,y))
    shifts.sort()
    result["lower"] = rounding(shifts[max(0,math.floor(.05*draws/tests)-1)])
    return result
