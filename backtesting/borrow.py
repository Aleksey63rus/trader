"""Длинные и заёмные позиции на одном исследовательском счёте. Никакой отправки поручений."""
from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

from backtesting.blend import Market
from backtesting.continuity import CASH,slice_order
from market_data.m5_terms import conditions
from research.short_plan import COSTS,MODELS
from risk.blend import signals,weights,modifier
from risk.recovery import Recovery
from risk.shorts import FAMILY,Holding,allowed,borrow,limits,policy
from risk.sizing import ZERO,grid,money,charge
from trend_models.short_signals import prepare


class Venue(Market):
    def __init__(self,inputs):
        super().__init__(inputs)
        self.down=prepare(self)
        self.memo={}

    def actions(self,t,side):
        key=t.model,side
        if key not in self.memo:
            out=defaultdict(dict)
            for s,rows in self.rows.items():
                for d in sorted(rows):
                    states=[(m,self.f.state(self,m,s,d) if side>0 else self.down[s][m].get(d,"flat"))
                            for m in MODELS[t.model]]
                    if any(x in ("enter","exit") for _,x in states):
                        out[d][s]=signals(states)
            self.memo[key]=dict(out)
        return self.memo[key]


class Account:
    """Ликвидные деньги, ожидаемые расчёты, заблокированные поступления и обязательства."""
    def __init__(self,venue,tape,t):
        self.v,self.tape,self.t=venue,tape,t
        self.book,self.pending,self.exit={},{},{}
        self.long=venue.actions(t,1) if t.side!="short" else {}
        self.short=venue.actions(t,-1) if t.side!="long" else {}
        self.shares=weights(MODELS[t.model],"base")
        self.long_cash=CASH
        self.sales=defaultdict(D)
        self.realized=ZERO
        self.debit=self.dividends=self.carry=self.fees=self.slip=self.monthly=ZERO
        self.guard=Recovery(None,CASH)
        self.last=self.last_month=None
        self.events=[]

    def values(self):
        longs=sum((p.value for p in self.book.values() if p.side>0),ZERO)
        short=sum((p.value for p in self.book.values() if p.side<0),ZERO)
        held=sum((p.basis for p in self.book.values() if p.side<0),ZERO)
        lent=self.realized+held-short-self.debit-self.carry
        liquid=self.long_cash+lent-self.monthly
        equity=liquid+sum(self.sales.values())+self.dividends+longs
        return equity,liquid,longs,short,lent,held

    def mark_open(self,d,session):
        for day in list(self.sales):
            if day<=d:
                self.long_cash+=self.sales.pop(day)
        for s,p in self.book.items():
            if p.side<0:
                cost=borrow(p.value,self.t.rate,self.last,d)
                self.carry+=cost
                self.events.append(dict(kind="borrow",symbol=s,source=p.source,side=-1,time="00:00",
                                        amount=cost,base=p.value,since=self.last,quantity=p.quantity))
            if session.main:
                q=session.bars[s]
                p.stop=grid(p.stop,q.tick,up=p.side<0)
                p.tick,p.lot=q.tick,q.lot
                if p.quantity%q.lot:
                    raise ValueError("Остаток не кратен лоту")
                p.stale=not q.observed
                if q.observed:
                    p.mark=q.open
        for ref,x in session.dividends.items():
            p=self.book.get(x.symbol)
            if not p:
                continue
            amount=money(p.quantity*x.per_share)
            if p.side<0:
                self.debit+=amount
            else:
                self.dividends+=amount
            self.events.append(dict(kind="dividend",symbol=x.symbol,source=p.source,side=p.side,
                                    reference=ref,time="00:00",amount=amount,quantity=p.quantity))

    def decide(self,d,closes):
        long,short=self.long.get(d,{}),self.short.get(d,{})
        for s in sorted(long.keys()|short.keys()):
            pos=self.book.get(s)
            if pos:
                active=(long if pos.side>0 else short).get(s)
                if active and pos.model in active["exits"]:
                    self.exit.setdefault(s,"Сигнал")
                continue
            for side,candidate in ((1,long.get(s)),(-1,short.get(s))):
                if not candidate or candidate["action"]!="buy":
                    continue
                stop=grid(closes[s]*(D(".96") if side>0 else D("1.04")),conditions(s,d)[1],up=side<0)
                self.pending[s]=(side,candidate["owner"],d,stop)
                break

    def expire(self,d):
        for s,(side,owner,source,_) in list(self.pending.items()):
            if (date.fromisoformat(d)-date.fromisoformat(source)).days>1:
                self.events.append(dict(kind="expired",symbol=s,side=side,model=owner,
                                        source=s+"/"+source,time="00:00"))
                del self.pending[s]

    def plan(self,d,session,paused):
        if not self.pending:
            return {}
        t=self.t
        nav,liquid,_,short,_,_=self.values()
        available=liquid-short/t.leverage
        budget=nav*D(".30")
        book=self.book.copy()
        tasks={}
        for s in sorted(self.pending,key=lambda k:(-self.pending[k][0],k)):
            side,owner,issued,stop=self.pending[s]
            q=session.bars[s]
            event=dict(kind="order",time="10:00",symbol=s,model=owner,source=s+"/"+issued,
                       side=side,qty=0,stop=stop)
            self.events.append(event)
            reason=None
            if side<0 and not allowed(d,"10:00",t.case):
                reason="Запрет"
            elif paused:
                reason="Просадка"
            elif not q.observed or any(p.stale for p in book.values()):
                reason="Нет открытия"
            elif len(book)>=3:
                reason="Три позиции"
            elif s in book:
                raise ValueError("Повтор")
            elif (q.open-stop)*side<=0:
                reason="За защитой"
            elif t.mode=="corr":
                factor,reason=modifier(self.v.f,self.v.primary,t.mode,s,issued,book)
                if factor:
                    reason=None
            if reason:
                event["reason"]=reason
                continue
            stop=grid(stop,q.tick,up=side<0)
            info=limits(q=q,side=side,model=owner,stop=stop,tariff=t.tariff,book=book,nav=nav,
                        available=available,spent=budget,share=self.shares[FAMILY[owner]],level=t.leverage,
                        sizing=t.sizing,reserved=short,factor=self.guard.factor)
            event.update(info,stop=stop,nav=nav)
            if not info["qty"]:
                continue
            qty=info["qty"]
            position=Holding(s,side,owner,s+"/"+issued,stop,q.open,q.lot,q.tick,q.sector,
                             qty,info["lot_cost"]*(qty//q.lot))
            book[s]=position
            budget-=info["nominal"]
            if side>0:
                available-=info["nominal"]
            else:
                available-=info["nominal"]/t.leverage
                short+=info["nominal"]
                if short>nav*t.leverage:
                    raise ArithmeticError("Превышен лимит новой продажи")
                event["reserved"]=short
            if available<0:
                raise ArithmeticError("Повторное использование денег")
            if side<0:
                # Учитываем плату за вход в остатке обеспечения для следующей заявки.
                available-=charge(info["high"],q.lot,policy(t.tariff,False))*(qty//q.lot)
            if available<0:
                raise ArithmeticError("Недостаточно обеспечения")
            tasks[s]=(replace(position,quantity=0,basis=ZERO),info)
            nav-=info["lot_cost"]*(qty//q.lot)-position.value if side>0 else position.value-position.basis
        self.pending.clear()
        return tasks

    def fill(self,d,p,part,entry,why):
        s,side,n=p.symbol,p.side,part["quantity"]
        if n%p.lot or n<=0:
            raise ValueError("Объём")
        if self.last_month!=d[:7]:
            self.last_month=d[:7]
            fee=D(COSTS[self.t.tariff][2])
            self.monthly+=fee
            if fee:
                self.events.append(dict(kind="monthly",time=part["time"],amount=fee,symbol="*",side=0))
        self.fees+=part["fee"]
        self.slip+=part["friction"]
        amount=part["amount"]
        if entry:
            if s not in self.book:
                self.book[s]=p
            if self.book[s] is not p:
                raise ValueError("Встречная покупка")
            p.quantity+=n
            p.basis+=amount
            if side>0:
                self.long_cash-=amount
        else:
            share=money(p.basis*n/p.quantity)
            p.quantity-=n
            p.basis-=share
            if side>0:
                self.sales[self.v.settled[d]]+=amount
            else:
                self.realized+=share-amount
            if p.quantity<0:
                raise ValueError("Лишнее закрытие")
            if not p.quantity:
                del self.book[s]
                self.exit.pop(s,None)
        self.events.append(dict(part,kind="entry" if entry else "exit",symbol=s,model=p.model,
                                source=p.source,side=side,reason=why,stop=p.stop,held=p.quantity))

    def execute(self,d,s,task,*,cover_from=None,early_at=None,entry_window=("10:01","10:15")):
        if task:
            p,info=task
            left=info["qty"]
        else:
            p=self.book[s]
            left=0
        short=p.side<0
        why=self.exit.get(s)
        if not task and not why and cover_from is None and early_at is None:
            day=self.v.rows[s][d]
            if (short and D(str(day["high"]))<p.stop) or (not short and D(str(day["low"]))>p.stop):
                return
        for bar in self.tape.rows(s,d):
            tag=bar[0]
            if p.quantity and not why and early_at and tag>=early_at:
                why=self.exit[s]="PA"
                left=0
            if short and p.quantity and not why and cover_from is not None and tag>=cover_from:
                why=self.exit[s]="Срок"
                left=0
            if p.quantity and why and (why!="Сигнал" or tag>="10:00"):
                part=slice_order(bar,p.quantity,p.lot,p.tick,policy(self.t.tariff,short),short,
                                 D("100000000000") if short else None)
                if part:
                    self.fill(d,p,part,False,why)
                    if not p.quantity:
                        return
                continue
            if left and entry_window[0]<=tag<=entry_window[1]:
                if (D(str(bar[1]))-p.stop)*p.side<=0 or short and not allowed(d,tag,self.t.case):
                    left=0
                else:
                    part=slice_order(bar,left,p.lot,p.tick,policy(self.t.tariff,not short),not short,info["high"])
                    if part and info["low"]<=part["price"]<=info["high"]:
                        self.fill(d,p,part,True,"Вход")
                        left=part["remaining"]
            if p.quantity and ((short and D(str(bar[2]))>=p.stop) or
                               (not short and D(str(bar[3]))<=p.stop)):
                why="Защита"
                self.exit[s]=why
                left=0
            if tag>=entry_window[1] and not p.quantity:
                break

    def tick(self,d,closes,session):
        self.events=[]
        self.mark_open(d,session)
        self.expire(d)
        if session.main:
            opening=self.values()[0]
            self.guard.observe(opening,not self.book)
            tasks=self.plan(d,session,self.guard.factor==0 or "Обеспечение" in self.exit.values())
            for s in sorted(set(self.book)|tasks.keys()):
                self.execute(d,s,tasks.get(s))
        for s,p in self.book.items():
            if s in closes:
                p.mark=closes[s]
                p.stale=False
        nav,liquid,long,short,lent,held=self.values()
        if nav<=0:
            raise ArithmeticError("Счёт исчерпан")
        previous=self.guard.resumes
        self.guard.observe(nav,not self.book,count=session.main)
        if self.guard.resumes!=previous:
            self.pending.clear()
        margin=short/self.t.leverage
        if short and liquid<margin/2:
            for s,p in self.book.items():
                if p.side<0:
                    self.exit[s]="Обеспечение"
        self.decide(d,closes)
        self.last=d
        return dict(day=d,equity=nav,long=long,short=short,held=held,short_net=lent,
                    long_net=nav-CASH-lent+self.monthly,monthly=self.monthly,carry=self.carry,
                    compensation=self.debit,dividends=self.dividends,fees=self.fees,slip=self.slip,
                    shares={s:p.side*p.quantity for s,p in self.book.items()},cash=self.long_cash,
                    due=sum(self.sales.values(),ZERO),margin=money(margin),events=self.events,
                    paused=self.guard.factor==0,margin_call=bool(short and liquid<margin/2))


def simulate(venue,tape,t):
    account=Account(venue,tape,t)
    return [account.tick(*item) for item in venue.schedule(t)]
