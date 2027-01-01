"""H8. Очередь до исполнения, независимые заявки и повтор после закрытого убытка."""
from collections import Counter,defaultdict
from datetime import date
from decimal import Decimal as D
from functools import lru_cache
from math import isclose

from backtesting.continuity import slice_order
from backtesting.selection import receive
from market_data.continuity import settlements
from risk.shorts import policy,allowed,fraction
from risk.sizing import charge,price_for
from trend_models.adaptive_exit import align
from trend_models.structure import budget,enrich,snap


def execute(c,b,bars,fee,instant=False,*,at="11:00"):
    """После отправки нельзя заменить бумагу. Для пробоя цена активации и исполнения различны."""
    side,tick = c["side"],D(str(c["tick"]))
    buy = side>0
    bar = None
    hit = ""
    if b["trigger"] is None:
        bar = next((r for r in bars if r[0]==at),None)
    else:
        for i,row in enumerate(bars):
            tag,op,high,low,_ = row
            touch = high>=b["trigger"] if buy else low<=b["trigger"]
            guard = c.get("invalidation",b["sl"])
            wrong = low<=guard if buy else high>=guard
            if wrong and not (touch and instant):
                return None,"Обе границы" if touch else "Отмена до входа",tag
            if touch:
                hit = tag
                if instant:
                    bar = list(row)
                    bar[1] = max(op,b["trigger"]) if buy else min(op,b["trigger"])
                elif i+1<len(bars):
                    bar = bars[i+1]
                break
        if not hit:
            return None,"Порог не достигнут",hit
    if not bar or (not buy and not allowed(c["start"],bar[0])):
        return None,"Нет часа или запрет",hit
    part = slice_order(bar,b["n"],c["lot"],tick,policy(fee,buy),buy,D(str(b["hi"])))
    if not part or not b["lo"]<=float(part["price"])<=b["hi"]:
        return None,"Вне цены или объёма",hit
    p,n = float(part["price"]),part["quantity"]
    sl = b["sl"] if b["sl"] is not None else round(align(p-side*.04*p,float(tick),side),8)
    risk = side*(p-sl)*n
    if risk<=0 or risk>b["risk"]+.0001 or n*p+float(part["fee"])>b["reserve"]+.001:
        raise ValueError("Превышение резерва "+c["id"])
    return dict(c,px=p,quantity=n,fee=float(part["fee"]),sl=sl,risk=risk,
                tag=bar[0],idea=b["idea"],rule=b["rule"]),"Вход",hit


@lru_cache(maxsize=200000)
def friction(op,tick,lot,fee,buy):
    terms = policy(fee,buy)
    px = price_for(D(str(op)),D(str(tick)),terms,buy=buy)
    return float(px),float(charge(px,lot,terms))/lot


def path(c,days,stream,fee,frame=8,*,turns=None,extension=None,early=False,replay=None):
    """Одна сделка. На счёт передаются только текущая оценка и созревшие исполнения."""
    p,n,side,s,tick,lot = (c[k] for k in ("px","quantity","side","symbol","tick","lot"))
    start,stop = c["start"]+" "+c["tag"],c["sl"]
    scale = stream[c["start"]]["factor"]
    costs,live = c["fee"],n
    best = adverse = borrow = gross = turnover = rights = 0.
    marks,changes,fills = [],[],[]
    pending = turn_day = None
    close = p
    for i,d in enumerate(days):
        row = stream.get(d)
        if not row:
            if side<0:
                borrow += round(live*close*.14*float(fraction(days[i-1],d)),2)
            marks.append(round(gross+side*live*(close-p)-costs-borrow+rights,5))
            continue
        ratio = scale/row["factor"]
        if i:
            rights += row["rights"]*ratio*side*live
            if side<0:
                borrow += round(live*close*row["borrow"],2)
            if not pending and (not row["member"] or d>=c["end"]):
                pending = "Выбытие" if not row["member"] else "Горизонт"
        close = row["close"]*ratio
        bars = row["bars"]
        if replay is not None:
            if i and not pending and bars:
                new_stop = replay.tighten(stop,best)
                if (new_stop-stop)*side>1e-8:
                    stop = new_stop
                    changes.append([d+" "+bars[0][0],stop,days[i-1]+" 23:59","Ход 1 R"])
            bars = replay.session(d,row,i,stop,pending,ratio,frame)
        for tag,opening,hi,lo,vol in bars:
            stamp = d+" "+tag
            if stamp<start:
                continue
            if stamp==start:
                changes.append([stamp,stop,c["day"],"Вход"])
            if c["owner"]=="pullback" and not pending and (i>3 or i==3 and int(tag[:2])>=row["cover"]):
                pending = "Срок"
            if pending:
                px,unit = friction(opening*ratio,tick,lot,fee,side<0)
                qty = min(live,int(vol/ratio)//10//lot*lot)
                if qty and lo*ratio<=px<=hi*ratio:
                    live -= qty
                    costs += qty*unit
                    gross += qty*(px-p)*side
                    turnover += qty*px
                    fills.append([stamp,qty,px,pending])
                    if not live:
                        net = gross-costs-borrow+rights
                        marks.append(round(net,5))
                        best = max(best,side*(px-p))
                        adverse = max(adverse,side*(p-px))
                        return dict(exit=stamp,price=round(turnover/n,8),reason=pending,sl=c["sl"],
                            last=stop,fee=round(costs,5),net=round(net,5),r=round(net/c["risk"],7),
                            borrow=round(borrow,5),rights=round(rights,5),marks=marks,
                            peak=round(p+side*best,8),mfe=round(best,8),mae=round(adverse,8),
                            changes=changes,fills=fills,**({"turn_day":turn_day} if turn_day else {}))
                continue
            if frame and (c["owner"]=="sweep" or c.get("follow")) and stamp>start:
                if extension is not None:
                    activated = extension.activate(stamp,stop)
                    if activated:
                        stop,known,center = activated
                        changes.append([stamp,stop,known,center])
                for sign,active,known,price,center in row["events"][str(frame)]:
                    if sign==side and active<=tag and start<known<=stamp and center>=start:
                        sl = snap(D(str(price))*D(str(ratio))-2*side*D(str(tick)),tick,side)
                        if (sl-stop)*side>1e-8 and sl>0:
                            if extension is None:
                                stop = sl
                                changes.append([stamp,sl,known,center])
                            else:
                                extension.offer(sl,known,center)
            if ((lo if side>0 else hi)*ratio-stop)*side<=1e-8:
                pending = "SL"
                if replay is not None:
                    replay.touch = stamp
                continue
            if extension is not None:
                extension.complete(stamp,hi*ratio,lo*ratio)
            if stamp>start:
                best = max(best,side*((hi if side>0 else lo)*ratio-p))
                adverse = max(adverse,side*(p-(lo if side>0 else hi)*ratio))
        marks.append(round(gross+side*live*(close-p)-costs-borrow+rights,5))
        if not pending:
            if (c["owner"] in row["exits"] or c["owner"]=="pa_turn" and i>=4 or
                    c["owner"]=="pullback" and close>=float(c["short"])):
                pending = "Сигнал"
            elif c["owner"]!="sweep" and side*row["market"]<-.03:
                pending = "Режим"
            elif early and i==2 and best<abs(p-c["sl"]) and (close-p)*side<0:
                pending = "Нет импульса"
            elif turns and turns.get(d)==-side:
                # Сигнал известен на закрытии. Исполнение не раньше следующей сессии.
                pending,turn_day = "Разворот",d
    raise ValueError("Неполный выход "+c["id"]+" "+str((days[-1],pending,live)))


def daily_events(stream,days):
    """Пять завершённых дневных свечей. Активация с начала следующей сессии."""
    window = []
    for day in days:
        row = stream.get(day)
        if not row or not row["member"]:
            window.clear()
            if row:
                row["events"]["24"] = []
            continue
        if window and window[-1][1]["factor"]!=row["factor"]:
            window.clear()
        events = row["events"]["24"] = []
        if len(window)==5:
            center,item = window[2]
            for sign,key in ((1,"low"),(-1,"high")):
                if all(sign*(other[key]-item[key])>0 for d,other in window if d!=center):
                    events.append([sign,"00:00",day+" 00:00",item[key],center+" 00:00"])
            window.pop(0)
        window.append((day,row))


class Market:
    def __init__(self,data,rates):
        self.tape = data["streams"]
        self.calendar = data["days"]
        for stream in self.tape.values():
            daily_events(stream,self.calendar)
        self.number = {d:i for i,d in enumerate(self.calendar)}
        self.market,self.peers = data["market"],data["groups"]
        self.rates = rates
        self.memo = {}

    def simulate(self,c,fee,frame):
        key = (c["id"],c["px"],c["quantity"],c["sl"],c["tag"],fee,
               frame if c["owner"]=="sweep" or c.get("follow") else 0)
        if key not in self.memo:
            dates = self.calendar[self.number[c["start"]]:self.number[c["end"]]+1]
            self.memo[key] = path(c,dates,self.tape[c["symbol"]],fee,frame)
        return self.memo[key]

    def signals(self,items):
        return [enrich(c,self.market[c["day"]],self.peers[c["day"]].get(c["symbol"],[0,0.])) for c in items]

    def retry(self,watch,day,tomorrow,frame,reclaim=False):
        """Событие повтора узнаём на закрытии. Первая попытка завершена."""
        c = watch["order"]
        s = c["symbol"]
        r = self.tape[s].get(day)
        if (not r or not r["member"] or c["owner"] in r["exits"] or
                r["factor"]!=self.tape[s][c["start"]]["factor"] or tomorrow>=c["end"]):
            return "cancel"
        for sign,_,known,value,center in r["events"][str(frame)]:
            if (sign==1 and watch["exit"]<center and known[:10]<=day and (reclaim or value>c["sl"])
                    and (watch["level"] is None or value>watch["level"])):
                watch.update(level=value,known=known,confirmed=day)
        if watch["level"] and watch["confirmed"]<day and r["low"]<=watch["level"]:
            return "cancel"
        prior = self.tape[s].get(self.calendar[self.number[day]-1])
        target = prior["high"] if reclaim and prior else c["px"]
        if (not watch["level"] or r["close"]<=max(target,watch["level"]) or r["market"]<-.03
                or (date.fromisoformat(tomorrow)-date.fromisoformat(day)).days>1):
            return None
        terms = self.tape[s].get(tomorrow,{})
        if not terms.get("member") or not terms.get("terms") or r["factor"]!=terms["factor"]:
            return "cancel"
        lot,tick = terms["terms"]
        # Исходный балл идеи сохраняется. Меняются опора, календарь и лимиты рынка.
        x = dict(c["x"],bull=r["market"]>.03,bear=r["market"]<-.03,
                 crisis=r["market"]<-.08)
        return dict(c,id=c["id"]+"/R"+str(frame)+"/"+day,day=day,start=tomorrow,
                 parent=c["id"],support=watch["level"],known=watch["known"],left=watch["left"],
                 lot=int(lot),tick=float(tick),previous=terms["volume"],x=x,
                 breadth=self.market[day]["breadth"],universe=self.market[day]["n"])


def batch(market,items,held,config,nav,cash,dd):
    """В 10Ч подаётся только этот набор. Все места резервируются до исполнения."""
    used = set(held)
    sectors = Counter(pos["order"]["sector"] for pos in held.values())
    sides = Counter(pos["order"]["side"] for pos in held.values())
    ranking = "priority" if config.ranking=="breadth" else "base"
    ordered = sorted(items,key=lambda c:(-c[ranking],c["symbol"],c["id"]))
    result = []
    for c in ordered:
        bars = market.tape[c["symbol"]].get(c["start"],{}).get("bars",[])
        op = next((r[1] for r in bars if r[0]=="10:00"),None)
        b = budget(c,config,op,nav,cash,dd)
        issuer,sector,side = c["issuer"],c["sector"],c["side"]
        if issuer in used:
            b["why"] = "Эмитент занят"
        elif len(used)>=3:
            b["why"] = "Все места заняты"
        elif config.dynamic and sectors[sector]>=2:
            b["why"] = "Лимит отрасли"
        elif sides[side]>=b["long" if side>0 else "short"]:
            b["why"] = "Лимит стороны"
        if b["why"]:
            b["n"] = 0
        else:
            cash -= b["reserve"]
            used.add(issuer)
            sectors[sector] += 1
            sides[side] += 1
        result.append((c,b,c[ranking]))
    return result


def account(market,cases,days,config,tariff,keep=False,*,planner=batch,after_close=None,
            entry_bars=None,executor=execute):
    orders = defaultdict(list)
    for c in cases:
        orders[c["start"]].append(c)
    settlement = settlements(days)
    held,watch,monthly = {},{},set()
    due = defaultdict(float)
    peak = nav = free = 100000.
    closed = withheld = fees = interest = dd = 0.
    curve,ledger,trades,decisions,changes = [],[],[],[],[]
    reasons = Counter()
    reversals = retries = sent = eligible = 0
    for j,d in enumerate(days):
        earned = round(free*market.rates[d],2) if config.carry and j else 0.
        interest += earned
        free += earned+receive(due,d)
        buffer = 299 if tariff=="trader" and d[:7] not in monthly else 0
        planned = planner(market,orders[d],held,config,nav,max(0.,free-buffer),1-nav/peak)
        for rank,(c,b,points) in enumerate(planned,1):
            order,action,hit = None,b["why"],""
            if b["n"]:
                sent += 1
                bars = market.tape[c["symbol"]][d]["bars"] if entry_bars is None else entry_bars(c)
                order,action,hit = executor(c,b,bars,tariff,config.instant)
            reasons[action] += 1
            retries += int(bool(c.get("parent")))
            if keep:
                decisions.append(dict(day=d,id=c["id"],owner=c["owner"],side=c["side"],rank=rank,
                    signal=c["day"],mode=b["mode"],cap=b["cap"],score=round(points,6),action=action,
                    requested=b["n"],sl=b["sl"],rule=b["rule"],threshold=b["trigger"],trigger_hour=hit,
                    budget=round(b["risk"],5),nav=nav,qty=order["quantity"] if order else 0,
                    lo=b["lo"],hi=b["hi"],parent=c.get("parent","")))
                if "initial" in c:
                    decisions[-1].update(initial=c["initial"],frame=c["follow"],
                                         booked=round(c["booked"],6),unit=b["unit"])
            if not order:
                continue
            outcome = market.simulate(order,tariff,order.get("follow",config.fb))
            reserve = round(order["px"]*order["quantity"]+order["fee"],6)
            held[c["issuer"]] = dict(order=order,result=outcome,reserve=reserve,age=0)
            watch.pop(c["issuer"],None)
            free -= reserve
        if len(held)>getattr(config,"slots",3) or free<-.01:
            raise ValueError("Сверх лимита")
        sides = Counter()
        for p in held.values():
            q = p["order"]
            sides[q["side"]] += q["px"]*q["quantity"]
        active = reserved = 0.
        for issuer,pos in list(held.items()):
            q,t,i = pos["order"],pos["result"],pos["age"]
            pos["age"] += 1
            if tariff=="trader" and d[:7] not in monthly and (
                    d==q["start"] or any(f[0][:10]==d for f in t["fills"])):
                monthly.add(d[:7])
                fees += 299
                free -= 299
            if t["exit"][:10]!=d:
                active += t["marks"][i]
                reserved += pos["reserve"]
                continue
            if len(t["marks"])!=i+1 or sum(z[1] for z in t["fills"])!=q["quantity"]:
                raise ValueError("Неполная ликвидация")
            due[settlement[d]] += pos["reserve"]+t["net"]-max(0.,t["rights"])
            withheld += max(0.,t["rights"])
            closed += t["net"]
            del held[issuer]
            trades.append(dict(id=q["id"],symbol=q["symbol"],side=q["side"],owner=q["owner"],
                sector=q["sector"],signal=q["day"],entry=q["start"]+" "+q["tag"],qty=q["quantity"],
                price=q["px"],rule=q["rule"],risk=round(q["risk"],6),parent=q.get("parent",""),
                idea=round(q["idea"],5),exit_price=t["price"],release=settlement[d],
                **{k:t[k] for k in ("exit","net","r","reason","sl","last","peak","mfe","mae","fee","rights","borrow")}))
            if "initial" in q:
                trades[-1].update(initial=q["initial"],frame=q["follow"],moves=len(t["changes"])-1)
            if keep:
                changes.extend(dict(id=q["id"],active=stamp,level=sl,known=known,center=center)
                               for stamp,sl,known,center in t["changes"])
            if after_close and t["reason"]=="Разворот" and j+1<len(days):
                reverse = after_close(q,trades[-1],days[j+1],t["turn_day"],t["fills"])
                if reverse:
                    if (reverse["start"]!=days[j+1] or reverse["issuer"]!=issuer
                            or reverse["side"]!=-q["side"] or reverse["day"]>=days[j+1]):
                        raise ValueError("Нарушен порядок переворота")
                    orders[days[j+1]].append(reverse)
                    reversals += 1
            if (config.retry and not q.get("parent") and q["owner"] in ("average","channel")
                    and t["reason"]=="SL"):
                left = q["idea"]-max(0.,-t["net"])
                if left>0:
                    eligible += 1
                    watch[issuer] = dict(order=q,exit=t["exit"],at=j,left=left,level=None)
        if j+1<len(days):
            for issuer,w in list(watch.items()):
                if j-w["at"]>=10:
                    del watch[issuer]
                    continue
                repeat = market.retry(w,d,days[j+1],config.retry,config.reclaim)
                if repeat:
                    del watch[issuer]
                    if repeat!="cancel":
                        orders[days[j+1]].append(repeat)
        start = nav
        nav = round(100000+closed+active-fees+interest,5)
        peak = max(peak,nav)
        dd = max(dd,1-nav/peak)
        if (free<-.01 or nav<=0 or not isclose(nav,
            free+sum(due.values())+withheld+reserved+active,abs_tol=.001)):
            raise ValueError("Не сходится баланс "+d)
        curve.append(round(nav,2))
        ledger.append(dict(day=d,nav=round(nav,2),cash=round(free,2),carry=earned,interest=round(interest,2),
            due=round(sum(due.values()),2),rights=round(withheld,2),reserved=round(reserved,2),
            floating=round(active,2),draw=round((1-nav/peak)*100,5),long=round(sides[1]/start*100,5),
            short=round(sides[-1]/start*100,5),free_pct=round(free/nav*100,5),opened=len(held)))
    if held or len(trades)!=reasons["Вход"] or sum(reasons.values())!=len(cases)+retries+reversals:
        raise ValueError("Незавершённый портфель")
    return dict(curve=curve,ledger=ledger,trades=trades,decisions=decisions,changes=changes,
                nav=round(nav,2),pct=round((nav-100000)/1000,5),dd=round(dd*100,5),monthly=fees,
                interest=round(interest,2),reasons=dict(reasons),retryable=eligible,retries=retries,sent=sent)
