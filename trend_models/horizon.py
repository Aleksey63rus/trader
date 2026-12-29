"""Признаки по закрытым сессиям. Код не обращается к хранилищам."""
from statistics import median

from trend_models.pa_levels import match
from trend_models.price_action import features

DETECTORS = ("vcp","avwap","retest")
TERMS = (20,60,120)


def consensus(values):
    votes = {x for x in values if x}
    return votes.pop() if len(votes)==1 else 0


def vcp(bars, volumes, t):
    if t<15:
        return 0
    ranges = []
    for j in (t-15,t-10,t-5):
        block = bars[j:j+5]
        ranges.append(max(b.high for b in block)/min(b.low for b in block)-1)
    if not ranges[0]>ranges[1]>ranges[2] or sum(volumes[t-5:t])>=sum(volumes[t-15:t-10]):
        return 0
    if 15*volumes[t]<=sum(volumes[t-15:t]):
        return 0
    prior = bars[t-15:t]
    return int(bars[t].close>max(b.high for b in prior))-int(bars[t].close<min(b.low for b in prior))


def anchored(bars, volumes, values, t):
    """Якорь выбирается один раз до сегодняшней свечи, доли сравниваются без округления."""
    if t<20:
        return 0,None
    for side in (1,-1):
        j = min(range(t-1,t-21,-1),key=lambda i:bars[i].low if side==1 else -bars[i].high)
        if t-j<3 or any(volumes[i]<=0 or not bars[i].low*volumes[i]<=values[i]<=bars[i].high*volumes[i]
                         for i in range(j,t+1)):
            continue
        qty, cash = sum(volumes[j:t]),sum(values[j:t])
        if (side*(bars[t-1].close*qty-cash)<=0 and
                side*(bars[t].close*(qty+volumes[t])-cash-values[t])>0):
            return side,dict(anchor=bars[j].time,price=float((cash+values[t])/(qty+volumes[t])))
    return 0,None


def retest(bars,t):
    if t<25:
        return 0,None
    for i in range(t-2,t-6,-1):
        prior = bars[i-20:i]
        top,bottom = max(b.high for b in prior),min(b.low for b in prior)
        side = int(bars[i].close>top)-int(bars[i].close<bottom)
        if not side:
            continue
        level = top if side>0 else bottom
        width = sum(max(bars[j].high,bars[j-1].close)-min(bars[j].low,bars[j-1].close)
                    for j in range(i-14,i))/56
        def distance(b):
            return side*((b.low if side>0 else b.high)-level)
        if (any(distance(b)<=width for b in bars[i+1:t]) or abs(distance(bars[t]))>width
                or side*(bars[t].close-level)<=0 or side*(bars[t].close-bars[t].open)<=0):
            return 0,None
        return side,dict(breakout=bars[i].time,level=float(level),radius=float(width))
    return 0,None


def measure(bars, volumes, values, t):
    if t<60 or median(values[t-19:t+1])<50_000_000:
        return None
    av, anchor = anchored(bars,volumes,values,t)
    test, pivot = retest(bars,t)
    flags = dict(vcp=vcp(bars,volumes,t),avwap=av,retest=test)
    side = consensus(flags.values())
    pa,zone = [],[]
    if any(flags.values()):
        for i in range(t-3,t+1):
            x = features(bars,i)
            if x and x["pa"]:
                pa.append(x["side"])
                if i>=121 and match(bars,i-1,x["side"]):
                    zone.append(x["side"])
    return dict(**flags,anchor=anchor,pivot=pivot,combined=side,pa=consensus(pa),
                zone=consensus(zone),value20=float(median(values[t-19:t+1])))


def signal(row,rule):
    if not row:
        return 0
    if rule in ("rank","regime"):
        return row.get(rule,0)
    name,_,suffix = rule.partition("_")
    side = row[name]
    if suffix and (row["pa"]!=side or (suffix=="fib" and row["zone"]!=side)):
        return 0
    return side


def strength(closes,index):
    if len(closes)!=121 or len(index)!=121 or any(v is None or v<=0 for v in index):
        return None
    return round(sum(float(closes[-1]/closes[-1-k])-index[-1]/index[-1-k] for k in TERMS)*100/3,8)


def regime(index):
    if len(index)<20 or any(v is None or v<=0 for v in index[-20:]):
        return 0
    avg = sum(index[-20:])/20
    return int(index[-1]>max(avg,index[-6]))-int(index[-1]<min(avg,index[-6]))


def rank(scores,trend):
    order = sorted(scores,key=lambda s:(-scores[s],s))
    n = len(order)
    width = n//5 if n>=15 else 0
    high = scores[order[width]] if width else None
    low = scores[order[-width-1]] if width else None
    result = {}
    for j,s in enumerate(order):
        v = scores[s]
        side = 0
        if width and v>max(high,0):
            side = 1
        if width and v<min(low,0):
            side = -1
        result[s] = dict(score=v,place=j+1,eligible=n,rank=side,regime=side if side==trend else 0)
    return result


def half(bar):
    value = 2*bar.close-bar.high-bar.low
    return int(value>0)-int(value<0)


def trigger(two,one,side):
    """Следующая часовая свеча должна быть отдельной и уже закрытой."""
    if (half(two)==side and half(one)==side and (one.close-two.close)*side>0):
        return True
    return False
