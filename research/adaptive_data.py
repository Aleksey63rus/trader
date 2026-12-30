"""H5-A. Общие точки входа, признаки закрытого дня и отдельная лента последующих событий."""
from collections import Counter,defaultdict
from datetime import date
from decimal import Decimal as D
from math import log,sqrt
from statistics import fmean,pstdev
import zlib

from backtesting.continuity import slice_order
from market_data.snapshots import ROOT,digest,encode
from research import fractal_publish
from research.exit_scale import factor
from research.exit_wide import ISSUER,SECTOR
from research.fractal_hours import prepare,times
from research.m1 import save
from research.protect_wide import setup
from research.protect_study import PROTOCOL as H5
from risk.shorts import allowed,policy,fraction

HOME = ROOT/"data/research/adaptive_20261230"
DOC = ROOT/"docs/ADAPTIVE_PROTOCOL.md"
PROTOCOL = "762878e1f20e73848aaaac4b0ab4591a2f9f139abc2a801b0a0aba309b9a5890"
HORIZON = 40
GROUPS = {
    "vol":"atrp hv rv ratio squeeze body gaps",
    "structure":"adx strength slope ma trend edge support resistance box",
    "signal":"side channel average pullback pa impulse breakout falsebreak gap_to_edge",
    "volume":"turnover relative flow liquidity",
    "regime":"bull bear calm crisis transition marketvol market20",
    "relative":"corr rs weekday sector"
}
FIELDS = [q for cols in GROUPS.values() for q in cols.split()]


def divide(x,y):
    return x/y if y else 0.


def adx(rows):
    moves = []
    for a,b in zip(rows[-28:-1],rows[-27:]):
        u,d = b[1]-a[1],a[2]-b[2]
        moves.append((u if u>max(0,d) else 0,d if d>max(0,u) else 0))
    values=[]
    for i in range(14):
        p,n=map(sum,zip(*moves[i:i+14]))
        values.append(100*divide(abs(p-n),p+n))
    return fmean(values)


def context(series,days,index,side,owner,snap,s):
    """days ограничены датой сигнала включительно. Нужны минимум 61 наблюдение."""
    a = [series[d] for d in days[-61:]]
    cl = [r[3] for r in a]
    px = cl[-1]
    def diff(x):return [log(y/z) for y,z in zip(x[1:],x)]
    ret,bench = diff(cl),diff([index[d] for d in days[-61:]])
    tr = [max(y[1],x[3])-min(y[2],x[3]) for x,y in zip(a,a[1:])]
    atr = fmean(tr[-14:])
    if atr<=0:
        raise ValueError("Нулевой ATR")
    lo,hi = min(b[2] for b in a[-20:]),max(b[1] for b in a[-20:])
    prev = max(b[1] for b in a[-21:-1]) if side>0 else min(b[2] for b in a[-21:-1])
    edge = min(b[2] for b in a[-5:]) if side>0 else max(b[1] for b in a[-5:])
    swing = snap.floors if side==1 else snap.ceilings
    support = max(snap.floors,default=D(str(lo)))
    resistance = min(snap.ceilings,default=D(str(hi)))
    vol = [b[4] for b in a[-21:]]
    market = sum(bench[-20:])
    marketvol = pstdev(bench[-20:])
    sign = 1 if market>.03 else -1 if market<-.03 else 0
    impulse = side*(px-cl[-2])/atr
    one = side*(px-prev)/atr
    hv = pstdev(ret[-20:])
    realised = sqrt(fmean(x*x for x in ret[-10:]))
    ma = fmean(cl[-20:])
    sectors = {"finance":0,"energy":1,"metal":2,"consumer":3,"utility":4,"telecom":5,"tech":6}
    x = dict(atrp=atr/px,hv=hv,rv=realised,ratio=divide(pstdev(ret[-5:]),hv),
        squeeze=divide(fmean(tr[-5:]),fmean(tr[-30:])),body=fmean(abs(r[3]-r[0]) for r in a[-10:])/atr,
        gaps=fmean(abs(r[0]/q[3]-1)>.01 for q,r in zip(a[-21:-1],a[-20:])),adx=adx(a),
        strength=side*sum(ret[-20:]),slope=side*(ma-fmean(cl[-25:-5]))/atr,ma=side*(px-ma)/atr,
        trend=side*snap.trend,edge=divide(px-lo,hi-lo),support=(px-float(support))/atr,
        resistance=(float(resistance)-px)/atr,box=(hi-lo)/atr,side=side,channel=int(owner=="channel"),
        average=int(owner=="average"),pullback=int(owner=="pullback"),pa=int(owner=="pa_turn"),
        impulse=impulse,breakout=one,falsebreak=int(one<0 and (a[-1][1 if side>0 else 2]-prev)*side>0),
        gap_to_edge=side*(px-edge)/atr,turnover=log(max(1,fmean(r[5] for r in a[-20:]))),
        relative=divide(vol[-1],fmean(vol[:-1])),
        flow=divide(sum(b[4]*(1 if b[3]>b[0] else -1) for b in a[-20:]),sum(vol[1:])),
        liquidity=log(max(1,min(r[5] for r in a[-20:]))),bull=int(sign==1),bear=int(sign==-1),
        calm=int(not sign),crisis=int(market<-.08 or marketvol>.03),
        transition=int(market*sum(bench[-40:-20])<0),marketvol=marketvol,market20=market,
        corr=divide(fmean(i*j for i,j in zip(ret,bench))-fmean(ret)*fmean(bench),pstdev(ret)*pstdev(bench)),
        rs=side*(sum(ret[-20:])-market),weekday=date.fromisoformat(days[-1]).weekday(),
        sector=sectors.get(SECTOR.get(s),7))
    levels = dict(close=px,atr=atr,local=a[-1][2 if side>0 else 1],edge=edge,
        pivot=float(swing[-1]) if swing else edge,wall=float(support if side>0 else resistance),
        opposite=float(resistance if side>0 else support),boundary=lo if side>0 else hi,
        impulse=hi-lo,ma=ma)
    return {k:round(x[k],9) for k in FIELDS},levels


def label(orders):
    if orders.get("long"):
        return 1,orders["long"]
    if "short" in orders:
        return -1,"pullback"
    if "pa" in orders:
        return orders["pa"],"pa_turn"
    return None


def build():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Неверный протокол")
    HOME.mkdir(parents=True,exist_ok=True)
    registration=dict(protocol=PROTOCOL,previous=H5,panel=fractal_publish.WIDE,fields=FIELDS)
    save(HOME/"registration.json",encode(registration))
    data,tape,_=prepare()
    old=fractal_publish.load("wide.z",fractal_publish.WIDE)
    v=setup(data,tape)
    from backtesting.pilot_metrics import plain
    if digest(plain(v.orders))!=old["orders"] or tape.proof!=old["proof"]:
        raise ValueError("Не совпали сигналы H3")

    days=data["dates"]
    from market_data.m5_iss import Archive, rows
    # IMOEX2 нужен для точного воспроизведения сигналов H3 в setup.
    # Для признаков выбора используем единый ряд IMOEX без сшивки.
    archive=Archive(HOME/"iss",offline=True)
    index={}
    for n in range(0,4500,500):
        batch=rows(archive.get("engines/stock/markets/index/boards/SNDX/securities/IMOEX/candles.json",
                   interval=24,start=n,**{"from":"2016-09-01","till":"2026-12-26"}),"candles")
        if not batch:
            break
        for b in batch:
            day=b["begin"][:10]
            if day in index or not 0<b["low"]<=min(b["open"],b["close"])<=max(b["open"],b["close"])<=b["high"]:
                raise ValueError("Повтор даты или некорректная свеча IMOEX")
            index[day]=b["close"]
    if digest(archive.requests)!="e00f7868f2fc9fa6727a1a3bf83d23634cf6dcb2c4113d93bedd1db6ae724e72" or list(index)!=sorted(index):
        raise ValueError("Другой выпуск IMOEX")
    rights=defaultdict(float)
    for d,r in v.rights.items():
        for pay in r.values():
            rights[pay.symbol,d]+=float(pay.per_share)
    cases,skipped=[],Counter()
    channels=defaultdict(dict)
    for i,d in enumerate(days):
        if d<"2017-02-01" or d>"2026-12-26":
            continue
        for s,orders in sorted(v.orders.get(d,{}).items()):
            candidate=label(orders)
            if not candidate or not v.eligible(s,d):
                continue
            side,owner=candidate
            def skip(why):
                skipped[why]+=1
            if i+HORIZON+1>=len(days) or days[i+HORIZON+1]>"2026-12-26":
                skip("Неполный календарный горизонт");continue
            nextday=days[i+1]
            if (date.fromisoformat(nextday)-date.fromisoformat(d)).days>1:
                skip("Срок заявки");continue
            if not v.member(s,nextday) or not tape.terms.get((s,nextday)) or factor(s,d)!=factor(s,nextday):
                skip("Выбытие или условия");continue
            if side<0 and not allowed(nextday,"11:00"):
                skip("Запрет шорта");continue
            hist=days[i-60:i+1]
            if (any(not index.get(q) or q not in data["series"][s] or
                    v.segments[s].get(q)!=v.segments[s].get(d) or factor(s,q)!=factor(s,d) for q in hist)
                    or (s,d) not in v.context):
                skip("Нет 61 непрерывного наблюдения");continue
            bars=tape.rows(s,nextday)
            op=next((D(str(r[1])) for r in bars if r[0]=="10:00"),None)
            r=next((r for r in bars if r[0]=="11:00"),None)
            if not op or not r:
                skip("Нет 10Ч или 11Ч");continue
            lot,tick=tape.terms[s,nextday]
            limit=op*D("1.01")
            # Одинаковый объём для всей библиотеки, включая вариант риска 8%.
            n=min(int(D(1000)/(limit*D(".08")+tick)),int(D(20000)/limit),
                  int(tape.volumes.get((s,nextday),0)*.10))//lot*lot
            if not n:
                skip("Лот или вчерашний объём");continue
            part=slice_order(r,n,lot,tick,policy("investor",side>0),side>0,limit)
            if not part or part["price"]>limit or part["price"]<op*D(".99"):
                skip("Нет исполнения в коридоре");continue
            x,levels=context(data["series"][s],hist,index,side,owner,v.context[s,d],s)
            known=v.context[s,d]
            snap=dict(atr=float(known.atr),trend=known.trend,floors=list(map(float,known.floors)),
                      ceilings=list(map(float,known.ceilings)))
            item=dict(id=s+"/"+d,symbol=s,issuer=ISSUER.get(s,s),sector=SECTOR.get(s,"other"),snapshot=snap,
                      day=d,start=nextday,end=days[i+HORIZON+1],side=side,owner=owner,px=float(part["price"]),
                      quantity=part["quantity"],tick=float(tick),lot=int(lot),fee=float(part["fee"]),
                      x=x,levels=levels,short=orders.get("short"))
            cases.append(item)
            channels[s][i+1]=True
    print("Сигналы",len(cases),skipped,flush=True)
    # Отдельная таблица исполнения. Её будущие строки не передаются модели выбора.
    streams={}
    for s,ids in channels.items():
        rows={}
        required={j for i in ids for j in range(i,i+HORIZON+1)}
        for j in sorted(required):
            d,prev=days[j],days[j-1]
            a=data["series"][s].get(d)
            snap=v.context.get((s,d))
            if not a or not snap:
                continue
            last=data["series"][s].get(prev)
            rate=float(fraction(prev,d))*0.14
            pivots=[]
            for side in (-1,1):
                for tag,event in v.levels[s,8].get((d,side),()):
                    if event.previous and event.prior_time[:10]>=v.segments[s].get(d,d):
                        pivots.append([side,tag,event.known,float(event.level),float(event.previous)])
            near=days[max(0,j-19):j+1]
            valid=[q for q in near if q in data["series"][s] and factor(s,q)==factor(s,d)]
            prices=[data["series"][s][q] for q in valid]
            close=[q[3] for q in prices]
            market=log(index[d]/index[near[0]]) if index.get(d) and index.get(near[0]) else 0
            rows[d]=dict(bars=tape.rows(s,d),high=a[1],low=a[2],close=a[3],
                prior=last[3] if last else None,ma=fmean(close[-10:]),
                floor=min(q[2] for q in prices[-3:]),ceiling=max(q[1] for q in prices[-3:]),
                trend=snap.trend,atr=float(snap.atr or 0),floors=list(map(float,snap.floors)),
                ceilings=list(map(float,snap.ceilings)),pivots=pivots,market=market,
                exits=v.orders.get(d,{}).get(s,{}).get("exits",[]),member=v.member(s,d),
                factor=float(factor(s,d)),borrow=rate,rights=rights[s,d],cover=int(times(d)[1][:2])-1)
        streams[s]=rows
    out=plain(dict(registration=digest(registration),cases=cases,excluded=dict(skipped),streams=streams,days=days))
    save(HOME/"engine.z",zlib.compress(encode(out),2))
    print("OK",digest(out),len(cases),len(streams),flush=True)


if __name__=="__main__":
    build()
