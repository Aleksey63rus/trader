"""Дополнительный ориентир после PA-RU-1. Одно утро, равные бюджеты семи акций."""
from contextlib import ExitStack
from decimal import Decimal as D
import hashlib

from backtesting.continuity import CASH, Tape, slice_order
from backtesting.pilot_metrics import drawdown
from backtesting.short_lab import Market
from market_data.snapshots import digest, encode
from research.m1 import csv_bytes, save
from research.pa_moex import DATES, FEES, HOME, NAMES, SOURCE, Test, source
from research.short_plan import COSTS
from risk.shorts import bounds, policy, total
from risk.sizing import capacity, money


def acquire(q, bars, tariff, budget):
    if not q.observed:
        return []
    rule = policy(tariff,True)
    _, limit = bounds(q,1)
    lot_price = total(limit,q.lot,q.lot,tariff,True)[0]
    qty = min(int(budget//lot_price)*q.lot,capacity(q,rule))
    fills = []
    for bar in bars:
        if qty<=0 or bar[0]>"10:15":
            break
        if bar[0]<"10:01":
            continue
        part = slice_order(bar,qty,q.lot,q.tick,rule,True,limit)
        if part:
            fills.append(part)
            qty = part["remaining"]
    if sum(x["amount"] for x in fills)>budget:
        raise ArithmeticError("Превышен начальный бюджет")
    return fills


def hold(schedule,tape,tariff):
    service = D(COSTS[tariff][2])
    budget = (CASH-service)/len(NAMES)
    start = None
    qty = {s:0 for s in NAMES}
    cash, rights, fees = CASH,D(0),D(0)
    curve, marks = [],{}
    for day,prices,session in schedule:
        for right in session.dividends.values():
            rights += money(qty[right.symbol]*right.per_share)
        if start is None and session.main:
            start = day
            for s in NAMES:
                for x in acquire(session.bars[s],tape.rows(s,day),tariff,budget):
                    cash -= x["amount"]
                    fees += x["fee"]
                    qty[s] += x["quantity"]
            if any(qty.values()):
                cash -= service
        marks.update(prices)
        value = sum(money(marks[s]*n) for s,n in qty.items() if n)
        curve.append(dict(day=day,equity=cash+rights+value))
    if not start or cash<0:
        raise ValueError("Нет первого утра или отрицательный остаток")
    final = curve[-1]["equity"]
    return dict(first=start,last=curve[-1]["day"],final=float(final),cash=float(cash),qty=qty,
                net_pct=float((final/CASH-1)*100),fees=float(fees),rights=float(rights),
                monthly=float(service) if any(qty.values()) else 0, **drawdown(curve),
                proof=digest([[x["day"],str(x["equity"])] for x in curve]))


def build():
    market = Market(source())
    with ExitStack() as stack:
        tape = Tape(stack)
        rows = [dict(period=p,tariff=f,**hold(market.schedule(Test(p,f)),tape,f))
                for p in DATES for f in FEES]
    return dict(source=SOURCE,results=rows)


def publish():
    report = build()
    data = csv_bytes(report["results"])
    print(digest(report),hashlib.sha256(data).hexdigest())
    for r in report["results"]:
        print(r["period"],r["tariff"],r["net_pct"],r["drawdown_pct"],r["cash"],r["rights"],r["qty"])
    dest = HOME/digest(report)
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/"hold.json",encode(report))
    save(dest/"hold.csv",data)


if __name__=="__main__":
    publish()
