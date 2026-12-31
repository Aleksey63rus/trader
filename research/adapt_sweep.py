"""H9. От пробоя до первого возврата. Одинаковый минутный вход во всех вариантах."""
from bisect import bisect_left
from collections import defaultdict,Counter
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal as D
from math import log
from statistics import fmean,median,pstdev
import json
import sys

from backtesting.continuity import Tape
from market_data.snapshots import ROOT,digest,encode
from research import pa_hours,pa_intraday_check
from research.adaptive_data import adx
from research.exit_data import inputs,NAMES
from research.fractal_study import HOURS
from research.management_data import inputs as index_data
from research.m1 import save
from research.short_plan import source
from research.structure_bench import paydays
from research.structure_breakout import FIRST,THROUGH,HOME as H8,trade,follow,hourly_stops
from research.structure_publish import BREAKOUT
from trend_models.adapt import period
from trend_models.false_breakout import bars,pivots,locks,scan,fifth
from trend_models.fractal_stop import structure

from research.adapt_config import HOME,PROTOCOL


def check():
    if digest((ROOT/"docs/ADAPT_PROTOCOL.md").read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Протокол H9 изменён")


def recover(series,points):
    """Фиксируем опору до прокола. Задержку знаем лишь на закрытии дня возврата."""
    known,levels,swings,watch = locks(points),{},[],{}
    for i,b in enumerate(series):
        for side,p in list(levels.items()):
            x = b.low if side==1 else b.high
            if (x-p.level)*side<0:
                del levels[side]
                watch[side] = (p,i,i,x)
        for p in known.get(b.day,[]):
            levels[p.side] = p
            if len(known[b.day])>1:
                swings.clear()
            elif swings and swings[-1].side==p.side:
                if (p.level-swings[-1].level)*p.side<=0:
                    swings[-1] = p
            else:
                swings.append(p)
        hit = []
        for s,(p,start,at,extreme) in list(watch.items()):
            price = b.low if s==1 else b.high
            if (price-extreme)*s<0:
                at,extreme = i,price
                watch[s] = (p,start,at,extreme)
            if (b.close-p.level)*s>0:
                if i>start:
                    wave = fifth(swings,p,extreme) and swings[-1].center[:10]<series[start].day
                    hit.append((i,p,wave,list(swings[-5:]) if wave else [],start,at))
                del watch[s]
            elif i-start>=2:
                del watch[s]
        if len(hit)==1:
            yield hit[0]


def rsi(rows,i):
    if i<14:
        return None
    moves = [rows[j][3]-rows[j-1][3] for j in range(i-13,i+1)]
    total = sum(abs(x) for x in moves)
    return 100*sum(max(x,0) for x in moves)/total if total else 50.


def atr(rows,i):
    return fmean(max(rows[j][1],rows[j-1][3])-min(rows[j][2],rows[j-1][3])
                 for j in range(i-13,i+1))


def features(rows,idx,i,p,start,at,chain,trend,market):
    if i<30:
        raise ValueError("Нет истории")
    s = p.side
    extreme = rows[at][2 if s>0 else 1]
    prior = idx[p.center[:10]]
    a,b = rsi(rows,prior),rsi(rows,at)
    v = rows[i][4]/fmean(r[4] for r in rows[i-20:i])
    depth = (float(p.level)-extreme)*s/atr(rows,start-1)
    x = dict(adx=adx(rows[i-27:i+1]),atrp=atr(rows,i)/rows[i][3],
             strength=s*log(rows[i][3]/rows[i-20][3]),trend=s*trend,crisis=market)
    frame,rule = period(x)
    wave = [float(q.level) for q in chain]
    return dict(lag=i-start,depth=round(depth,7),volume=round(v,6),extreme=extreme,
        rsi_ref=a,rsi_low=b,divergence=None if a is None else (b-a)*s>0,
        wave4=wave[-1] if wave else None,
        wave_ratio=abs(extreme-wave[4])/abs(wave[1]-wave[0]) if wave else None,
        selected=frame,rule=rule,**x)


def aggregate(rows):
    out = []
    filters = {"Все":lambda q:True,"До 0,25 ATR":lambda q:q["depth"]<=.25,
        "0,25–0,75 ATR":lambda q:.25<q["depth"]<=.75,"Более 0,75 ATR":lambda q:q["depth"]>.75,
        "Объём ≥ 1,5":lambda q:q["volume"]>=1.5,"Объём < 1,5":lambda q:q["volume"]<1.5,
        "Дивергенция":lambda q:q["divergence"],"Без дивергенции":lambda q:q["divergence"] is False,
        "Геометрия 5 / 3":lambda q:q["wave"],"Волна 5 короче 1":lambda q:q["wave"] and q["wave_ratio"]<1,
        "5 / 3 и RSI":lambda q:q["wave"] and q["divergence"],
        "Цена за порогом":lambda q:q["entry"] and (q["price"]-q["trigger"])*q["side"]>=0,
        "Цена вернулась":lambda q:q["entry"] and (q["price"]-q["trigger"])*q["side"]<0}
    for window,lo,hi in (("all","2017","2027"),("C","2024","2027"),("2022","2022","2023")):
        for lag in (0,1,2):
            for side in (0,1,-1):
                sel = [q for q in rows if lo<=q["day"]<hi and q["lag"]==lag and side in (0,q["side"])]
                for key,f in filters.items():
                    chunk = [q for q in sel if f(q)]
                    g = [q for q in chunk if q["complete"]]
                    r = dict(window=window,lag=lag,side=side,group=key,n=len(chunk),
                             filled=sum(bool(q["entry"]) for q in chunk),pairs=len(g))
                    for t in ("base","h4","h8","day","week","rule"):
                        net = [q["paths"][t]["pct"] for q in g]
                        risk = [q["paths"][t]["r"] for q in g]
                        out.append(dict(r,method=t,mean=fmean(net) if net else None,
                            median=median(net) if net else None,worst=min(net,default=None),
                            mean_r=fmean(risk) if risk else None,wins=sum(x>0 for x in net)))
    return out


def run(verify=False):
    check()
    old = json.loads((H8/"breakout_v3.json").read_bytes())
    if digest(old)!=BREAKOUT:
        raise ValueError("Исходная проверка H8")
    control = {r["id"]:r for r in old["trades"] if r["frame"]=="D"}
    src = source()
    raw,days,pays = src[:3]
    idx = {d:j for j,d in enumerate(days)}
    main = inputs()
    index = index_data()["index"]
    if days!=main["dates"] or days[-1]!=THROUGH:
        raise ValueError("Календарь")
    hourly = pa_hours.prepare(src)
    if hourly["key"]!=HOURS:
        raise ValueError("Часы")
    pa_intraday_check.repair(hourly,src)
    cash = defaultdict(dict)
    for (s,d),group in paydays(days,pays).items():
        cash[s][d] = sum(D(r["amount"]) for r in group)
    signals,steps = [],[]
    with ExitStack() as stack:
        tape = Tape(stack)
        for symbol in NAMES:
            daily = {r["date"]:r for r in raw[symbol] if r["valid"] and r["date"]<=THROUGH}
            primary = [daily[d] for d in days]
            rows = [main["series"][symbol][d] for d in days]
            if any(row[:5]!=[r[k] for k in ("open","high","low","close","volume")]
                   for row,r in zip(rows,primary)):
                raise ValueError("Другие OHLCV "+symbol)
            seq = list(bars(primary,"D",THROUGH))
            pts = pivots(seq,"D")
            week = pivots(list(bars(daily.values(),"W",THROUGH)),"W")
            trends = structure(pts,days)
            events,weekly = defaultdict(list),defaultdict(list)
            for dest,stream in ((events,pts),(weekly,week)):
                for p in stream:
                    j = bisect_left(days,p.known[:10])
                    if j<len(days):
                        dest[days[j],p.side].append(p)
            now = [(idx[b.day],p,w,c,idx[b.day],idx[b.day]) for b,p,w,c in scan(seq,pts)]
            used = {q[0] for q in now}
            later = [q for q in recover(seq,pts) if q[0] not in used]
            batch = []
            for i,p,w,c,start,at in sorted(now+later,key=lambda x:x[0]):
                day = days[i]
                if day<FIRST:
                    continue
                path = [index[d] for d in days[i-20:i+1]]
                crisis = log(path[-1]/path[0])<-.08 or pstdev(log(b/a) for a,b in zip(path,path[1:]))>.03
                x = features(rows,idx,i,p,start,at,c,trends[day],crisis)
                bar = seq[i]
                if i>start:
                    # Противоположный край берётся только у свечи возврата.
                    bar = replace(bar,**({"low":seq[at].low} if p.side>0 else {"high":seq[at].high}))
                q,moves = trade(symbol,"D",bar,p,w,c,days,daily,tape,events,cash[symbol],
                                  origin="fractal" if i==start else "delay"+str(i-start))
                steps.extend(dict(method="day",**z) for z in moves)
                q.update(trigger_high=float(seq[i].high),trigger_low=float(seq[i].low),
                         breached=days[start],extreme_day=days[at],**x)
                if q["entry"]:
                    out,moves = follow(q,days,daily,weekly,cash[symbol],tape,True)
                    q.update({"w_"+k:out.get(k) for k in ("exit","exit_px","net","pct","r","reason","last")})
                    steps.extend(dict(method="week",**z) for z in moves)
                batch.append(q)
            steps.extend(dict(method=m["frame"],**m) for m in hourly_stops(symbol,hourly["data"]["symbols"][symbol],
                days,daily,batch,{},cash[symbol],tape))
            for q in batch:
                if not q["lag"]:
                    prior = control.pop(q["id"])
                    if any(q.get(k)!=prior.get(k) for k in ("hit","price","entry","qty","sl","net","pct","r",
                          "h4_net","h8_net","fixed_pct","status","complete","wave","points")):
                        raise ValueError("Другой контроль "+q["id"])
                paths = {key:{k:q.get(prefix+k) for k in ("exit","exit_px","net","pct","r","reason","last")}
                         for key,prefix in (("day",""),("week","w_"),("h4","h4_"),("h8","h8_"))}
                paths["base"] = dict(exit=q["fixed_exit"],exit_px=q["fixed_px"],pct=q["fixed_pct"],r=q["fixed_r"])
                paths["rule"] = paths[{4:"h4",8:"h8",24:"day",168:"week"}[q["selected"]]]
                if q["complete"] and any(v["pct"] is None for v in paths.values()):
                    raise ValueError("Не завершён "+q["id"])
                q["paths"] = paths
            signals.extend(batch)
            tape.cache.clear()
            print(symbol,len(batch),flush=True)
    if control or len({r["id"] for r in signals})!=len(signals):
        raise ValueError("Покрытие H8")
    result = dict(protocol=PROTOCOL,baseline=BREAKOUT,signals=signals,steps=steps,groups=aggregate(signals))
    HOME.mkdir(parents=True,exist_ok=True)
    dest = HOME/"minute.json"
    if not verify:
        save(dest,encode(result))
    if dest.read_bytes()!=encode(result):
        raise ValueError("Иной повтор")
    print(digest(result),Counter(q["lag"] for q in signals),len(steps))


if __name__=="__main__":
    run("--verify" in sys.argv)
