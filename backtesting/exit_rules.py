"""H2. Управление уже открытой позицией, без брокерских заявок."""
from dataclasses import dataclass, replace
from decimal import Decimal as D

from backtesting.continuity import slice_order
from backtesting.horizon import Account
from backtesting.short_lab import cover_time
from risk.shorts import policy, allowed
from risk.sizing import grid, ZERO

RULES={
    "add":"PA в кластере + М6–М8 · контроль", "base":"М6–М8 без PA",
    "even":"К входу после 1R", "half":"К входу после 0,5R",
    "tight":"Исходная защита 2%", "wide":"Исходная защита 6%",
    "trail":"Следовать за ценой на 2%", "atr":"Следовать на 2 ATR",
    "part":"Половина при 1R + защита остатка", "hour":"Встречный PA на 2Ч",
    "switch":"Отбор по режиму рынка", "pause":"Без входов в боковике",
    "joint":"Режим рынка + перенос при 1R",
}
MOVING={"even","half","trail","atr","part","joint"}
FILTER={"switch","pause","joint"}


def permit(rule,regime,side,model):
    if rule not in FILTER or regime is None:
        return True
    if not regime:
        return rule!="pause" and model=="pa_turn"
    return side==regime


@dataclass
class Tracker:
    cost: D=ZERO
    qty: int=0
    price: D=ZERO
    risk: D=ZERO
    best: D=ZERO
    armed: bool=False
    partial: int=0

    def add(self,p,part):
        self.cost+=part["price"]*part["quantity"]
        self.qty+=part["quantity"]
        self.price=self.cost/self.qty
        self.risk=(self.price-p.stop)*p.side
        self.best=self.price
        if self.risk<=0:
            raise ValueError("Вход уже за защитой")

    def advance(self,p,rule,bar,atr):
        # Вызывается после проверки уже действующего стопа. В этой минуте ордер не исполняется.
        if rule not in ("atr","trail") and self.armed:
            return False
        side=p.side
        mark=D(str(bar[2] if side>0 else bar[3]))
        if (mark-self.best)*side>0:
            self.best=mark
        if rule in ("trail","atr"):
            if rule=="atr" and atr is None:
                return False
            gap=2*atr if rule=="atr" else self.best*D(".02")
            price=self.best-side*gap
        else:
            if (self.best-self.price)*side<self.risk*(D(".5") if rule=="half" else 1):
                return False
            self.armed=True
            price=self.price
            if rule=="part":
                self.partial=(p.quantity//p.lot//2)*p.lot
        price=grid(price,p.tick,up=side<0)
        if price>0 and (price-p.stop)*side>0:
            p.stop=price
            return True
        return False


class Managed(Account):
    entry_start,entry_end="10:01","10:15"
    has_targets=False

    def cover(self,d):
        return cover_time(d)

    def __init__(self,v,tape,t):
        super().__init__(v,tape,replace(t,version="base" if t.version=="base" else "add"))
        self.rule=t.version
        self.track={}
        self.log=[]

    @property
    def dynamic(self):
        return self.rule in MOVING

    def decide(self,d,closes):
        super().decide(d,closes)
        regime=self.v.regimes.get(d)
        for s,(side,owner,issue,stop) in list(self.pending.items()):
            if issue!=d:
                continue
            if not permit(self.rule,regime,side,owner):
                self.log.append(dict(day=d,symbol=s,kind="filter",mode=regime,side=side,model=owner))
                del self.pending[s]
            elif self.rule in ("tight","wide"):
                gap=D(".02") if self.rule=="tight" else D(".06")
                self.pending[s]=(side,owner,d,closes[s]*(1-side*gap))

    def fill(self,d,p,part,entry,why):
        super().fill(d,p,part,entry,why)
        if not self.dynamic:
            return
        if entry:
            self.track.setdefault(p.symbol,Tracker()).add(p,part)
        elif not p.quantity:
            self.track.pop(p.symbol,None)

    def scheduled(self,d,p):
        return ()

    def rows(self,s,d):
        return self.tape.rows(s,d)

    def advance(self,p,tracker,bar,atr):
        return tracker.advance(p,self.rule,bar,atr)

    def execute(self,d,s,task):
        if not self.dynamic and self.rule!="hour":
            return super().execute(d,s,task)
        p=task[0] if task else self.book[s]
        short=p.side<0
        why=self.exit.get(s)
        due=None
        if p.model=="pullback" and not task and self.v.number[d]>=self.due[s]:
            due=self.cover(d) if self.v.number[d]==self.due[s] else "00:00"
        # Не применять утренний сигнал к позиции, которой ещё не было.
        early=self.v.two.get((s,d,-p.side),()) if self.rule=="hour" and not task else ()
        count=task[1]["qty"] if task else 0
        atr=self.v.atr.get((s,d))
        changes=iter(self.scheduled(d,p))
        change=next(changes,None)
        targets=self.has_targets
        for bar in self.rows(s,d):
            tag=bar[0]
            while change and change[0]<=tag:
                if p.quantity and not why and self.apply_change(d,p,tag,change[1]):
                    count=0
                change=next(changes,None)
            if p.quantity and not why:
                if due and tag>=due:
                    why="Срок"
                elif early and tag>=early[0]:
                    why="PA 2Ч"
                if why:
                    self.exit[s]=why
                    count=0
            if p.quantity and why and (why!="Сигнал" or tag>="10:00"):
                self.sell(d,p,bar,p.quantity,why)
                if not p.quantity:
                    return
                continue
            entered=False
            if count and self.entry_start<=tag<=self.entry_end:
                info=task[1]
                if (D(str(bar[1]))-p.stop)*p.side<=0 or short and not allowed(d,tag,self.t.case):
                    count=0
                else:
                    part=slice_order(bar,count,p.lot,p.tick,policy(self.t.tariff,not short),not short,info["high"])
                    if part and info["low"]<=part["price"]<=info["high"]:
                        self.fill(d,p,part,True,"Вход")
                        count=part["remaining"]
                        entered=True
            if not p.quantity:
                if tag>=self.entry_end:
                    return
                continue
            tracker=self.track.get(s)
            if targets and not why and not entered and self.requested.get(p.source):
                self.reduce(d,p,bar)
                if not p.quantity:
                    return
            if tracker and tracker.partial and not why and (D(str(bar[1]))-p.stop)*p.side>0:
                tracker.partial-=self.sell(d,p,bar,tracker.partial,"Часть")
            if (short and bar[2]>=float(p.stop)) or (not short and bar[3]<=float(p.stop)):
                why=self.exit[s]="Защита"
                count=0
                continue
            if targets and not why and not entered and self.cross(d,p,bar):
                count=0
            if tracker and not why and not entered and self.advance(p,tracker,bar,atr):
                self.log.append(dict(kind="move",source=p.source,day=d,symbol=s,time=tag,
                                     stop=str(p.stop),best=str(tracker.best),entry=str(tracker.price)))
                count=0
        if due and s in self.book:
            self.exit.setdefault(s,"Срок")

    def sell(self,day,p,bar,n,why):
        buy=p.side<0
        part=slice_order(bar,n,p.lot,p.tick,policy(self.t.tariff,buy),buy,D("1e11") if buy else None)
        if not part:
            return 0
        self.fill(day,p,part,False,why)
        return part["quantity"]
