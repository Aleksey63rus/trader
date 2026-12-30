"""Сценарий одного предопределённого входа H5-A. У каждой ветви собственное состояние."""
from dataclasses import dataclass
from decimal import Decimal as D
from math import isfinite
from risk.shorts import policy,fraction
from risk.sizing import charge,price_for
from trend_models.adaptive_exit import initial,align


@dataclass(frozen=True)
class PositionClose:
    """Только сведения к завершению текущей сессии для внешнего правила."""
    date: str
    sessions: int
    side: int
    quantity: int
    entry: float
    risk: float
    stop: float
    best: float
    adverse: float
    close: float
    atr: float
    trend: int
    market: float
    tick: float


@dataclass(frozen=True)
class PositionHour:
    """Состояние после проверки прежнего стопа на завершённом часе."""
    stamp: str
    sessions: int
    side: int
    entry: float
    risk: float
    stop: float
    best: float
    adverse: float
    pivots: tuple


@dataclass(frozen=True)
class Adjustment:
    """Решение со следующего интервала. Пустое решение сохраняет текущие уровни."""
    stop: float | None = None
    target: float | None = None
    exit: bool = False


def prepare_path(case,days,stream,*,tariff="investor"):
    index=days.index(case["start"])
    side,lot=case["side"],case["lot"]
    tick=D(str(case["tick"]))
    buy=side<0
    terms=policy(tariff,buy)
    path=[]
    for i,d in enumerate(days[index:index+41]):
        day=stream.get(d)
        if not day:
            if not path:
                raise ValueError("Отсутствует открытие позиции")
            # Приостановка. Нет свечи или возможности исполнить заявку.
            path.append(dict(date=d,paused=True,close=path[-1]["close"],
                             borrow=float(fraction(path[-1]["date"],d))*.14,bars=[]))
            continue
        ratio=stream[case["start"]]["factor"]/day["factor"]
        if ratio!=1:
            # Единица учёта позиции — акция в шкале входа, как в H3.
            day={**day,**{k:day[k]*ratio for k in
                 ("high","low","close","ma","floor","ceiling","atr","rights")},
                 "floors":[v*ratio for v in day["floors"]],"ceilings":[v*ratio for v in day["ceilings"]]}
        tape=[]
        for tag,op,hi,lo,vol in day["bars"]:
            if not i and tag<"11:00":
                continue
            op,hi,lo,vol=op*ratio,hi*ratio,lo*ratio,int(vol/ratio)
            px=price_for(D(str(op)),tick,terms,buy=buy)
            capacity=(int(vol)//10//lot)*lot if D(str(lo))<=px<=D(str(hi)) else 0
            moves=[(known,align(side*min(side*a,side*b)*ratio,float(tick),side)-side*float(tick))
                   for sign,t,known,a,b in day["pivots"] if sign==side and t<=tag]
            tape.append((tag,hi,lo,op,float(px),capacity,float(charge(px,lot,terms))/lot,moves))
        path.append(dict(day,bars=tape,date=d,prior=path[-1]["close"] if path else day["prior"]))
    return path


def dynamic(case,price,side,risk,day,multiplier):
    if not day["atr"]:
        return None
    span=max(risk,day["atr"]*(3+side*day["trend"])*multiplier)
    candidates=day["ceilings" if side>0 else "floors"]
    span=min([span]+[side*(p-price) for p in candidates if side*(p-price)>=risk])
    value=align(price+side*span,case["tick"],-side)
    return value if value>0 else None


def evaluate(c,path,stop_name,mode,*,on_close=None,on_hour=None,journal=None):
    """После проверки действующей защиты правила могут подтянуть её на следующий интервал."""
    p,side,qty,tick,lot=c["px"],c["side"],c["quantity"],c["tick"],c["lot"]
    l,x=c["levels"],c["x"]
    stop=initial(stop_name,p,qty,side,tick,x,l)
    risk=(p-stop)*side
    if risk<=0 or stop<=0:
        raise ValueError("Неверная защита")
    level=stop
    live=qty
    mark=-c["fee"]
    fee=c["fee"]
    carry=rights=realized=0.
    best=worst=0.
    reached=False
    arm=None
    pending=None
    target=None
    adaptive=mode in ("profit","profit27","profit33","dynamic")
    relay=mode in ("relay","profit","profit27","profit33")
    multiple={"profit27":.9,"profit33":1.1}.get(mode,1.)
    if mode in ("tp","tpATR","level","band","extension","trend"):
        dist={"tp":2*risk,"tpATR":3*l["atr"],"level":side*(l["opposite"]-p),"band":3*x["hv"]*p,
              "extension":.618*l["impulse"],"trend":(3+x["trend"])*l["atr"]}[mode]
        if dist>0:
            target=align(p+side*max(risk,dist),tick,-side)
    if adaptive:
        target=dynamic(c,p,side,risk,c["snapshot"],multiple)
    if target and target<=0:
        target=None
    portions=min((qty//lot*3+5)//10,(qty//lot-1)//2)*lot if mode=="parts" else 0
    tranches=0
    sales=0.
    prices=[]
    history=[]
    marks=[]
    extreme=p
    af=.02
    did_trail=False
    last_atr=l["atr"]
    if journal is not None:
        journal.update(fills=prices,protection=[],marks=marks)
    for i,d in enumerate(path):
        date=d["date"]
        if d.get("paused"):
            if side<0:
                carry+=round(live*d["close"]*d["borrow"],2)
            marks.append(round(realized+side*live*(d["close"]-p)-fee-carry+rights,5))
            continue
        if i:
            rights+=d["rights"]*side*live
            if side<0:
                carry+=round(live*(d["prior"] or p)*d["borrow"],2)
            if (not d["member"] or i>=40) and (not pending or pending[0]=="Часть"):
                pending=("Выбытие" if not d["member"] else "Горизонт",live)
        for tag,hi,lo,op,px,capacity,per_fee,moves in d["bars"]:
            stamp=date+" "+tag
            opening=not i and tag=="11:00"
            if journal is not None:
                changes=journal["protection"]
                if not changes or changes[-1][1]!=stop:
                    changes.append([stamp,stop])
            if not opening:
                if relay and arm or mode=="parts":
                    for known,sl in moves:
                        if known>(arm if relay else c["start"]+" 11:00") and (sl-stop)*side>1e-8:
                            stop=sl
                            did_trail=True
                    if journal is not None and changes[-1][1]!=stop:
                        changes.append([stamp,stop])
                if c["owner"]=="pullback" and (i>3 or i==3 and int(tag[:2])>=d["cover"]):
                    if not pending or pending[0]=="Часть":
                        pending=("Срок",live)
                if pending:
                    if pending[0]=="Часть" and (op-stop)*side<=0:
                        pending=("SL",live)
                        continue
                    reason,count=pending
                    q=min(capacity,count)
                    if q:
                        live-=q
                        fee+=q*per_fee
                        sales+=px*q
                        realized+=q*(px-p)*side
                        prices.append((stamp,q,px,reason))
                        if live==0:
                            net=realized-fee-carry+rights
                            marks.append(round(net,5))
                            gained=(px-p)*side
                            best=max(best,gained)
                            worst=max(worst,-gained)
                            return dict(net=round(net,5),r=round(net/(risk*qty),7),risk=round(risk,7),
                                mfe=round(best/risk,6),mae=round(worst/risk,6),days=i+1,exit=stamp,
                                reason=reason,price=round(sales/qty,8),sl=round(level,8),last=round(stop,8),
                                gross=round(realized,5),fee=round(fee,5),borrow=round(carry,5),
                                rights=round(rights,5),reached=reached,marks=marks,
                                protected=bool(did_trail and reason=="SL" and net>0),
                                parts=len(prices),turn=round(2*qty*tick,6))
                        pending=(reason,count-q) if q<count else None
                    if reason!="Часть":
                        continue
            # При неизвестном порядке внутри часа прежний стоп имеет приоритет.
            if side*( (lo if side>0 else hi)-stop)<=1e-8:
                pending=("SL",live)
                continue
            if opening:
                continue
            change=side*((hi if side>0 else lo)-p)
            adverse=-side*((lo if side>0 else hi)-p)
            worst=max(worst,adverse)
            new=change>best
            best=max(best,change)
            if best>=risk-1e-8:
                reached=True
            if target and change>=side*(target-p)-1e-8:
                pending=("TP",live)
                continue
            if portions and tranches<2 and change>=(tranches+1)*risk-1e-8:
                n=2 if change>=2*risk-1e-8 else 1
                pending=("Часть",(pending[1] if pending else 0)+(n-tranches)*portions)
                tranches=n
            if on_hour is not None:
                candidate=on_hour(PositionHour(stamp,i+1,side,p,risk,stop,best,worst,tuple(moves)))
                if candidate is not None:
                    if not isfinite(candidate) or candidate<=0 or (candidate-p)*side>best+1e-8:
                        raise ValueError("Невозможная защита по закрытому часу")
                    candidate=align(candidate,tick,side)
                    if candidate<=0:
                        raise ValueError("Нулевой часовой стоп")
                    if side*(candidate-stop)>1e-8:
                        stop=candidate
                        did_trail=True
            if not new:
                continue
            gap=None
            if relay or mode in ("even","even09","even11"):
                barrier={"even09":.9,"even11":1.1}.get(mode,1.)
                if not arm and best>=risk*barrier-1e-8:
                    arm=stamp
                    gap=best
            elif mode.startswith("give") and reached:
                gap=best*int(mode[-2:])/100
            elif mode=="tighten" and reached:
                gap=best*(.5 if best<2*risk else .35 if best<3*risk else .2)
            elif mode=="percent":
                gap=.02*(p+side*best)
            elif mode in ("atr","atr18","atr22","vol"):
                a=last_atr
                if a>0:
                    k={"atr":2.,"atr18":1.8,"atr22":2.2,"vol":min(3,max(1.5,2*a/l["atr"]))}[mode]
                    gap=a*k
            if gap is not None:
                sl=align(p+side*(best-gap),tick,side)
                if sl>0 and side*(sl-stop)>1e-8:
                    stop=sl
                    did_trail=True
        mark=realized+side*live*(d["close"]-p)-fee-carry+rights
        marks.append(round(mark,5))
        last_atr=d["atr"]
        if pending and pending[0]!="Часть":
            continue
        if (c["owner"] in d["exits"] or c["owner"]=="pa_turn" and i>=4 or
                c["owner"]=="pullback" and d["close"]>=float(c["short"])):
            pending=("Сигнал",live)
            continue
        if (mode in ("time","time9","time11") and i+1>={"time":10,"time9":9,"time11":11}[mode] or
                mode=="stall" and i>=4 and best<.5*risk or mode=="regime" and d["market"]*side<-.03 or
                mode=="adaptive" and i+1>=(20 if d["trend"]==side else 5 if d["trend"]==-side else 10)
                or mode=="break" and d["trend"]==-side):
            pending=("Режим" if mode in ("regime","break") else "Время",live)
            continue
        if adaptive:
            next_tp=dynamic(c,p,side,risk,d,multiple)
            if next_tp and (next_tp-d["close"])*side>0:
                target=next_tp
        if on_close is not None:
            update=on_close(PositionClose(date,i+1,side,live,p,risk,stop,best,worst,
                                          d["close"],last_atr,d["trend"],d["market"],tick))
            if not isinstance(update,Adjustment):
                raise TypeError("Ожидается Adjustment")
            if update.exit:
                pending=("Правило",live)
                continue
            for value,direction in ((update.stop,-side),(update.target,side)):
                if value is None:
                    continue
                if not isfinite(value) or value<=0 or direction*(value-d["close"])<=0:
                    raise ValueError("Неверный уровень следующей сессии")
                value=align(value,tick,-direction)
                if value<=0:
                    raise ValueError("Нулевой уровень после округления")
                if direction==side:
                    target=value
                elif side*(value-stop)>1e-8:
                    stop=value
                    did_trail=True
        if not i:
            continue
        history.append(d["high"] if side>0 else d["low"])
        sl=None
        if mode=="chandelier" and d["atr"]:
            sl=(max(history[-22:]) if side>0 else min(history[-22:]))-side*3*d["atr"]
        elif mode=="ma":
            sl=d["ma"]-side*tick
        elif mode=="sequence":
            sl=(d["floor"] if side>0 else d["ceiling"])-side*tick
        elif mode=="swing":
            pivots=d["floors" if side>0 else "ceilings"]
            if pivots:
                sl=pivots[-1]-side*tick
        elif mode=="pace" and d["atr"]:
            pace=(d["close"]-d["prior"])*side/d["atr"]
            sl=p+side*(best-d["atr"]*(2.5 if pace>.5 else 1.3))
        elif mode=="sar":
            if (history[-1]-extreme)*side>0:
                extreme=history[-1]
                af=min(.2,af+.02)
            sar=stop+af*(extreme-stop)
            edge="low" if side>0 else "high"
            sl=side*min(side*sar,side*d[edge],side*path[i-1].get(edge,d[edge]))
        if sl and sl>0:
            sl=align(sl,tick,side)
            if (sl-stop)*side>1e-8:
                stop=sl
                did_trail=True
    if journal is not None:
        journal.update(open_qty=live,stop=stop,pending=pending,borrow=carry,fee=fee,rights=rights,
                       best=best,adverse=worst)
    return None
