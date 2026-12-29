"""Изолированная надстройка PA-RU-1 над учётом заёмных позиций М6–М8."""
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal as D

from backtesting.short_lab import Experiment, Market
from market_data.moex_hours import hours
from research.short_lab_plan import Trial, NAMES
from trend_models.pa_levels import Trigger, crossing, read
from trend_models.price_action import candles

LABELS = {
    "base":"М6–М8 без изменений", "exit":"Выход по PA на Д",
    "fib_exit":"Выход по PA в кластере", "8H":"Выход по PA на 8Ч",
    "4H":"Выход по PA на 4Ч", "2H":"Выход по PA на 2Ч",
    "turn":"Вход по PA", "fib":"Вход по PA в кластере",
    "early":"PA до выхода за край", "rs":"PA и сила к IMOEX2",
    "fail":"Ложный пробой 20", "fixed":"Неподвижный вход",
    "move":"Сдвигающийся вход", "add":"М6–М8 и вход в кластере",
}
INTRADAY = ("8H","4H","2H")
ORDERS = ("fixed","move")
CORE = ("base","exit","fib_exit",*INTRADAY,"add")


@dataclass(frozen=True)
class Test(Trial):
    version: str = "base"

    @property
    def key(self):
        return "/".join(map(str,(self.period,self.tariff,self.version,self.side,self.leverage,self.case)))

    @property
    def reference(self):
        return replace(self,version="base").key


def relative(bars, index):
    if len(bars)!=21 or any(not v or v<=0 for v in index) or len(index)!=21:
        return 0
    idx = list(map(lambda x:D(str(x)),index))
    delta = bars[-1].close*idx[0]-bars[0].close*idx[-1]
    last, average = idx[-1], sum(idx[1:])/20
    if delta>0 and last>max(average,idx[-6]):
        return 1
    if delta<0 and last<min(average,idx[-6]):
        return -1
    return 0


class StudyMarket(Market):
    def __init__(self, inputs, intraday):
        super().__init__(inputs)
        self.daily, self.notes, self.ready = {}, defaultdict(dict), {}
        idx = inputs[3]["context"]["index"]
        sessions = sorted(self.main)
        for s in NAMES:
            rows = candles((r["date"],r["open"],r["high"],r["low"],r["close"])
                           for r in inputs[0][s] if r["valid"])
            series = {x.time:x for x in rows}
            ex = {d for d,rights in self.cashflows.items() if any(x.symbol==s for x in rights.values())}
            for i, bar in enumerate(rows):
                d = bar.time
                self.daily[s,d] = (rows[i-1],bar)
                note = read(rows,i,ex)
                if note:
                    j = self.number.get(d, -1)
                    days = sessions[j-20:j+1] if j>=20 else []
                    note["rs"] = relative([series[x] for x in days],[idx.get(x) for x in days])
                    self.notes[d][s] = note
        for x in intraday:
            d, tag = x["known"][:10], x["known"][11:16]
            if d in self.main and hours(d,primary=True).contains(tag):
                self.ready.setdefault((x["symbol"],d,str(x["size"])+"H",x["side"]),tag)


def setup(note, version):
    if note["excluded"]:
        return 0
    if version in ORDERS:
        return note["side"] if note["inside"] else 0
    if version=="fail":
        return note["fail"]
    if not note["pa"]:
        return 0
    if version in ("fib","add") and not note["zone"]:
        return 0
    if version=="early" and note["simple"] or version=="rs" and note["rs"]!=note["side"]:
        return 0
    return note["side"]


def window(stamp):
    when = datetime.strptime(stamp,"%H:%M")
    return tuple((when+timedelta(minutes=k)).strftime("%H:%M") for k in (1,15))


class Portfolio(Experiment):
    def __init__(self, market,tape,t):
        super().__init__(market,tape,t)
        self.variant = t.version
        if self.variant not in CORE:
            self.long,self.short = {},{}
        self.watch, self.turn_due, self.reasons = {}, {}, {}
        self.extras, self.attempts = [], []

    def decide(self,d,closes):
        super().decide(d,closes)
        notes = self.v.notes.get(d,{})
        for s,p in self.book.items():
            if p.model=="pa_turn" and d in self.v.main and self.v.number[d]+1>=self.turn_due[s]:
                self.exit.setdefault(s,"Сигнал")
            if self.variant in ("exit","fib_exit") and s not in self.exit:
                n = notes.get(s)
                if (n and n["pa"] and not n["excluded"] and n["side"]==-p.side
                        and (self.variant=="exit" or n["zone"])):
                    self.exit[s]="Сигнал"
                    self.reasons[s]=d
        if self.variant in CORE and self.variant!="add":
            return
        for s,n in notes.items():
            if s==self.t.omit or s in self.book or s in self.pending or s in self.watch:
                continue
            if self.variant=="add" and (s in self.long.get(d,{}) or s in self.short.get(d,{})):
                continue
            side = setup(n,self.variant)
            if not side or side>0 and self.t.side=="short" or side<0 and self.t.side=="long":
                continue
            if self.variant in ORDERS:
                hi,lo = D(n["high"]),D(n["low"])
                self.watch[s] = Trigger(side,d,hi if side>0 else lo,lo if side>0 else hi)
            else:
                self.pending[s] = (side,"pa_turn",d,closes[s]*(D(".96") if side>0 else D("1.04")))

    def plan(self,d,session,paused):
        if not self.watch:
            return super().plan(d,session,paused)
        quotes = session.bars.copy()
        for s,order in sorted(self.watch.items()):
            q = quotes[s]
            level,stop = order.prices(q.tick)
            if q.observed and (q.open-stop)*order.side>0:
                ref = max(q.open,level) if order.side>0 else min(q.open,level)
                quotes[s]=q.model_copy(update=dict(open=ref,high=ref,low=ref,close=ref))
            self.pending[s]=(order.side,"pa_turn",order.source,stop)
        tasks = super().plan(d,session.model_copy(update={"bars":quotes}),paused)
        self.windows = {}
        for s,order in list(self.watch.items()):
            level, stop = order.prices(quotes[s].tick)
            state,tag = crossing(self.tape.rows(s,d),order.side,level,stop)
            record = dict(day=d,symbol=s,side=order.side,signal=order.source,level=str(level),stop=str(stop),
                          count=order.days+1,state=state,hit=tag,approved=s in tasks)
            self.attempts.append(record)
            if state=="hit" and s in tasks:
                self.windows[s]=window(tag)
            else:
                tasks.pop(s,None)
            if state!="wait" or order.days>=2 or paused:
                self.watch.pop(s)
            else:
                prior,today=self.v.daily[s,d]
                self.watch[s]=order.advance(prior,today,self.variant=="move")
        return tasks

    def execute(self,d,s,task):
        extra = {}
        if task and self.variant in ORDERS:
            extra["entry_window"]=self.windows[s]
        if not task and self.variant in INTRADAY:
            early = self.v.ready.get((s,d,self.variant,-self.book[s].side))
            if early:
                extra["early_at"]=early
        super().execute(d,s,task,**extra)
        if extra.get("early_at") and s in self.book:
            self.exit.setdefault(s,"PA")

    def fill(self,d,p,part,entry,why):
        s=p.symbol
        if entry and p.model=="pa_turn" and not p.quantity:
            self.turn_due[s] = self.v.number[d]+5
        if not entry and (why=="PA" or why=="Сигнал" and s in self.reasons):
            self.extras.append(dict(day=d,time=part["time"],source=p.source,side=p.side,
                symbol=s,signal=self.reasons.get(s),price=str(part["price"]),qty=part["quantity"]))
        super().fill(d,p,part,entry,why)
        if not p.quantity:
            self.turn_due.pop(s,None)
            self.reasons.pop(s,None)

    def entry_check(self,d,order,stamp):
        if self.variant not in ORDERS:
            return "10:01"<=stamp<="10:15"
        row=next(x for x in self.attempts if x["day"]==d and x["symbol"]==order["symbol"])
        if row["state"]!="hit" or not row["approved"] or row["signal"]>=d:
            return False
        begin,end=window(row["hit"])
        return begin<=stamp<=end
