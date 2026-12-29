"""Дневные решения М6–М8 + PA для исторических составов и новых наблюдений."""
from collections import defaultdict
from decimal import Decimal as D

from backtesting.fractal import Structural
from backtesting.pilot import transitions
from research.exit_wide import ISSUER
from research.m5_protocol import WINDOWS
from risk.blend import signals
from trend_models.pa_levels import read
from trend_models.price_action import candles
from trend_models.pullback import accepts, opportunities


def decisions(series, segments, dates, benchmark, excluded, eligible):
    """Сброс окон на разрывах. Только приоритеты сигналов, без размеров поручений."""
    out = defaultdict(dict)
    for s, values in series.items():
        parts = defaultdict(list)
        for d in dates:
            if d in values and d in segments[s]:
                parts[segments[s][d]].append(d)
        for group in parts.values():
            if not any(eligible(s,d) for d in group):
                continue
            bars = candles((d,*values[d][:4]) for d in group)
            rows = [dict(date=b.time, open=b.open, high=b.high, low=b.low, close=b.close) for b in bars]
            rising = {m:transitions(rows, m, WINDOWS[m][1]) for m in ("average","channel")}
            weak = {x["day"]:x for x in opportunities(group, {r["date"]:r for r in rows}, benchmark, excluded[s])
                    if accepts(x, "both")}
            for i,d in enumerate(group):
                states = [(m, r.get(d,"unknown")) for m,r in rising.items()]
                if any(v in ("enter","exit") for m,v in states):
                    long = signals(states)
                    out[d][s] = dict(long=long["owner"] if long["action"]=="buy" else None, exits=long["exits"])
                if not eligible(s,d):
                    continue
                if d in weak:
                    out[d].setdefault(s,{})["short"] = weak[d]["high"]
                if s not in out.get(d,{}):
                    note = read(bars,i,excluded[s])
                    if note and note["pa"] and note["zone"] and not note["excluded"]:
                        out[d][s] = dict(pa=note["side"])
    return out


class Combined(Structural):
    # Одна очередь заявок на младшем интервале для всех правил, включая контроль.
    dynamic = True

    def __init__(self,v,tape,t):
        super().__init__(v,tape,t)
        self.notices = []

    def decide(self,d,closes):
        if d not in self.v.main:
            return
        choices = self.v.orders.get(d,{})
        for s,p in self.book.items():
            timed = p.model=="pa_turn" and self.v.number[d]+1 >= self.turn_due[s]
            failed = (p.model=="pullback" and s in closes and
                      closes[s] >= self.v.orders[p.source.split("/")[1]][s]["short"])
            if timed or failed or p.model in choices.get(s,{}).get("exits",[]):
                self.exit.setdefault(s,"Сигнал")
        if d not in self.v.timely:
            return
        used = {ISSUER.get(s,s) for s in self.book}
        for s,x in sorted(choices.items()):
            if not self.v.eligible(s,d) or s in self.book or s not in closes:
                continue
            if x.get("long") and self.t.side!="short":
                side, owner = 1,x["long"]
            elif "short" in x and self.t.side!="long":
                side, owner = -1,"pullback"
            elif "pa" in x and self.t.side!=("short" if x["pa"]>0 else "long"):
                side, owner = x["pa"],"pa_turn"
            else:
                continue
            issuer = ISSUER.get(s,s)
            if issuer in used:
                self.notices.append(dict(day=d,symbol=s,reason="Эмитент занят"))
                continue
            used.add(issuer)
            self.pending[s] = (side,owner,d,closes[s]*(1-D(".04")*side))
