"""М6 и М8. Только закрытые D. Даты, по которым нет наблюдения, не заполняются."""
from collections import defaultdict
from datetime import date
from math import prod
from statistics import fmean, pstdev, stdev, correlation

from backtesting.m5_seven import SECTOR
from backtesting.pilot_metrics import returns


def reversion(prices):
    """Границы замораживаются до выхода за нижний край. Возврат нужен на следующей D."""
    active, out = None, []
    for i,price in enumerate(prices):
        state = "flat"
        if active:
            lower, level, entered = active
            if price >= level or price < lower or i-entered >= 10:
                active, state = None, "exit"
            else:
                state = "hold"
        elif i >= 21:
            history = prices[i-21:i-1]
            mid = fmean(history)
            lower = mid - 2*pstdev(history)
            if prices[i-1] < lower <= price < mid:
                active, state = (lower,mid,i), "enter"
        out.append(state)
    return out


def rank(candidates):
    valid = [(score,s) for s,(score,value) in candidates.items()
             if score is not None and value is not None and value >= 100_000_000]
    return [s for _,s in sorted(valid,key=lambda pair:(-pair[0],pair[1]))]


def common(series, days, i, n):
    if i < n-1:
        return None
    values = [series.get(d) for d in days[i+1-n:i+1]]
    return None if None in values else values


def regime(index, days):
    window, out, last = [], {}, None
    for day in days:
        current = date.fromisoformat(day)
        if last and (current-last).days > 7:
            window.clear()
        last = current
        price = index.get(day)
        if price is None or price <= 0:
            window.clear()
        else:
            window = (window+[price])[-61:]
        result = dict(day=day,direction="unknown",vol_pct=None,reduce=False)
        if len(window)==61:
            sigma = stdev(b/a-1 for a,b in zip(window[-21:-1],window[-20:]))
            down = window[-1] < fmean(window[-60:])
            result.update(direction="down" if down else "up",vol_pct=round(sigma*100,5),
                          reduce=down or sigma >= .02)
        out[day] = result
    return out


def statistics_by_name(rows, dividends, days):
    income, changes, mean = defaultdict(float), defaultdict(dict), defaultdict(dict)
    for item in dividends:
        income[item["symbol"],item["ex"]] += float(item["amount"])
    for s, series in rows.items():
        parts = defaultdict(list)
        for d in days:
            if d in series:
                parts[series[d]["segment"]].append(d)
        for segment in parts.values():
            prices = [float(series[d]["close"]) for d in segment]
            mean[s].update(zip(segment,reversion(prices)))
            for i,d in enumerate(segment[1:],1):
                changes[s][d] = (prices[i]+income[s,d])/prices[i-1]-1
    return changes, mean


class Features:
    def __init__(self, market, dividends, index):
        self.days = market.days
        self.ids = {d:i for i,d in enumerate(self.days)}
        self.context = regime(index,self.days)
        self.changes, self.mean = statistics_by_name(market.rows,dividends,self.days)
        self.ranked, self.strength, self.stress = [], defaultdict(dict), {}
        selected = set()
        for i,d in enumerate(self.days):
            xs = [c.get(d) for c in self.changes.values()]
            self.stress[d] = None not in xs and fmean(xs) <= -.02
            if not i or d[:7]==self.days[i-1][:7]:
                continue
            candidates = {}
            for s,series in self.changes.items():
                window = common(series,self.days,i,63)
                value = market.rows[s].get(d,{}).get("previous_median")
                candidates[s] = (prod(1+x for x in window)-1 if window else None,value)
            ordered = rank(candidates)
            if len(ordered)<4:
                continue
            chosen = set(ordered[:3])
            for s in chosen | selected:
                self.strength[s][d] = "enter" if s in chosen else "exit"
            selected = chosen
            self.ranked.append(dict(day=d,eligible=ordered,selected=ordered[:3],
                                    scores={s:round(candidates[s][0]*100,6) for s in ordered}))

    def pair(self, s, other, d):
        a,b = (common(self.changes[name],self.days,self.ids[d],60) for name in (s,other))
        if not a or not b or min(len(set(a)),len(set(b)))<2:
            return None
        return correlation(a,b)

    def sigma(self, s, d):
        xs = common(self.changes[s],self.days,self.ids[d],20)
        return stdev(xs) if xs else None

    def state(self, market, model, s, d):
        if model=="mean":
            return self.mean[s].get(d,"unknown")
        if model=="strength":
            return self.strength[s].get(d,"flat")
        return market.signals[s][model,"base"].get(d,"unknown")

    def selection(self, lo, hi):
        """Отдельная диагностика. Результат следующего месяца не используется для отбора."""
        rows = [r for r in self.ranked if lo <= r["day"] <= hi]
        for r,t in zip(rows,rows[1:]):
            x,y = self.ids[r["day"]], self.ids[t["day"]]
            values = {s:common(self.changes[s],self.days,y,y-x) for s in r["eligible"]}
            result = dict(**r,until=t["day"],leaders=None,uniform=None)
            if all(values.values()):
                gains = {s:100*(prod(1+v for v in xs)-1) for s,xs in values.items()}
                result.update(leaders=round(fmean(gains[s] for s in r["selected"]),6),
                              uniform=round(fmean(gains.values()),6))
            yield result


def overlap(a,b,stress):
    if [r["day"] for r in a] != [r["day"] for r in b]:
        raise ValueError("Периоды не совпадают")
    x,y = returns(a),returns(b)
    corr = correlation(x,y) if min(len(set(x)),len(set(y)))>1 else None
    common_stock = sector = both = losses = bad = jointly_bad = 0
    for left,right,u,v in zip(a[1:],b[1:],x,y,strict=True):
        p,q = set(left["shares"]),set(right["shares"])
        both += bool(p and q)
        common_stock += bool(p & q)
        sector += bool({SECTOR[s] for s in p} & {SECTOR[s] for s in q})
        losses += u<0 and v<0
        if stress[left["day"]]:
            bad += 1
            jointly_bad += u<0 and v<0
    return dict(days=len(x),both=both,same=common_stock,sector=sector,losses=losses,stress=bad,
                stressed_losses=jointly_bad,corr=None if corr is None else round(corr,5))
