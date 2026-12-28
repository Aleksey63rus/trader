"""Отражение направленных правил, без переноса будущего отбора назад."""
from decimal import Decimal as D

from backtesting.pilot import transitions
from trend_models.alternatives import reversion


def bearish(rows):
    # При смене знака меняются местами high и low. Ни один множитель из будущего не нужен.
    reflected=[dict(date=r["date"],close=-D(str(r["close"])),high=-D(str(r["low"])),
                    low=-D(str(r["high"]))) for r in rows]
    results={m:transitions(reflected,m,n) for m,n in
             (("channel",(20,10)),("average",50),("momentum",126))}
    results["mean"]=dict(zip([r["date"] for r in rows],reversion([float(r["close"]) for r in reflected]),strict=True))
    results["strength"]={}
    return results


def losers(ranked):
    selected=set()
    out={}
    for r in ranked:
        order=sorted(r["eligible"],key=lambda s:(r["scores"][s],s))
        current=set(order[:3])
        for s in selected|current:
            out[s,r["day"]]="enter" if s in current else "exit"
        selected=current
    return out


def prepare(market):
    out={s:bearish([rows[d] for d in sorted(rows)]) for s,rows in market.rows.items()}
    for (s,day),state in losers(market.f.ranked).items():
        out[s]["strength"][day]=state
    return out
