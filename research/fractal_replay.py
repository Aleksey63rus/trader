"""Изолированная проверка двигателя виртуальных счетов на старых котировках."""
from contextlib import ExitStack
from collections import defaultdict
from types import SimpleNamespace

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from market_data.m5_terms import conditions
from market_data.snapshots import digest
from research.exit_data import inputs, NAMES
from research.exit_wide import Universe
from research.fractal_paper import MODELS, simulate
from research.fractal_signals import decisions
from research.fractal_study import prepare


def replay():
    market,_ = prepare()
    panel = inputs()
    days = [d for d in panel["dates"] if "2025-01-01"<=d<"2026-01-01"]
    prior = [d for d in panel["dates"] if d<days[0]][-420:]
    dates = prior+days
    series = {s:{d:panel["series"][s][d] for d in dates} for s in NAMES}
    benchmark = dict(zip(panel["dates"],panel["benchmark"],strict=True))
    eligible = set(days)
    orders = decisions(series,panel["segments"],dates,benchmark,defaultdict(set),lambda s,d:d in eligible)
    v = Universe(dict(dates=dates,series=series),orders,[])
    v.timely, v.levels, v.atr = eligible,market.levels,{}
    v.eligible = lambda s,d:d in eligible
    quotes = {d:session.bars for d,_,session in market.schedule(Test("all","investor")) if d in eligible}
    with ExitStack() as stack:
        tape = SimpleNamespace(rows=Tape(stack).rows,quotes=quotes,
                               terms={(s,d):conditions(s,d) for s in NAMES for d in days})
        prefix = simulate(v,tape,days[:70])
        result = simulate(v,tape,days)
        if any(prefix[d]!=result[d] for d in prefix):
            raise ValueError("Изменилось начало виртуального журнала")
    for name in MODELS:
        events = [e for r in result.values() for e in r[name]["events"]]
        moves = sum(len(r[name]["moves"]) for r in result.values())
        counts = {k:sum(e["kind"]==k for e in events) for k in ("entry","exit","borrow")}
        if not all(counts.values()) or name!="add" and not moves:
            raise ValueError("Недостаточное покрытие "+name)
        print(name,counts,moves)
    print("OK",len(result),digest(result))


if __name__=="__main__":
    replay()
