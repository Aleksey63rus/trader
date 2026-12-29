"""H1. Резерв на открытии и проверка младших интервалов только после их закрытия."""
from dataclasses import replace
from decimal import Decimal as D

from backtesting.pa_moex import Portfolio, window
from backtesting.short_lab import Experiment, Market
from research.short_plan import NAMES
from trend_models.horizon import signal

LABELS = {
    "base":"Контроль М6–М8", "add":"Контроль + PA в кластере",
    "turn":"PA на 1Д", "large":"PA → 8Ч → 4Ч", "small":"PA → 2Ч → 1Ч",
    "chain":"PA → 8Ч → 4Ч → 2Ч → 1Ч", "chain_add":"Контроль + цепочка",
    "vcp":"Сжатие VCP", "avwap":"Возврат за AVWAP", "retest":"Повторный тест",
    "vcp_pa":"VCP + PA", "avwap_pa":"AVWAP + PA", "retest_pa":"Тест + PA",
    "vcp_fib":"VCP + PA в зоне", "avwap_fib":"AVWAP + PA в зоне", "retest_fib":"Тест + PA в зоне",
    "rank":"Сила к IMOEX2", "regime":"Сила и режим IMOEX2",
    "combined":"Три модели вместе", "combined_pa":"Три модели + PA",
    "combined_fib":"Три модели + PA в зоне", "joined":"Контроль + три модели с PA",
    "ranked":"Три модели + сила", "ranked_pa":"Три модели + сила + PA",
}
MERGED = {"base","add","chain_add","joined"}
LARGE = {"large","chain","chain_add"}
SMALL = {"small","chain","chain_add"}


def direction(model,note,observation,votes):
    if model in {"turn","add","small",*LARGE}:
        if not note or not note["pa"] or note["excluded"] or (model=="add" and not note["zone"]):
            return 0
        side = note["side"]
        if model in LARGE and any(votes.get(k,{}).get("side")!=side for k in ("8","4")):
            return 0
        return side
    if model in ("ranked","ranked_pa"):
        side = signal(observation,"combined_pa" if model=="ranked_pa" else "combined")
        return side if side and side==signal(observation,"regime") else 0
    return signal(observation,"combined_pa" if model=="joined" else model)


class Venue(Market):
    def __init__(self,inputs,notes,data,frames):
        super().__init__(inputs)
        self.notes = notes
        self.panel = data["panel"]
        self.frames = frames
        self.blocked = {(s,d) for s in NAMES for d in data["ex"][s]}
        self.previous = dict(zip(inputs[1][1:],inputs[1][:-1]))


class Account(Portfolio):
    def __init__(self,market,tape,t):
        # Переиспользуем оба исходных потока только при добавлении на свободное место.
        mode = "base" if t.version in MERGED else "turn"
        super().__init__(market,tape,replace(t,version=mode))
        self.t,self.variant=t,"base"
        self.checks=[]

    def decide(self,d,closes):
        super().decide(d,closes)
        model=self.t.version
        if model=="base":
            return
        for s in NAMES:
            if s==self.t.omit or s in self.book or s in self.pending or s not in closes:
                continue
            if model in MERGED and (s in self.long.get(d,{}) or s in self.short.get(d,{})):
                continue
            if model not in {"turn","add","small",*LARGE} and (
                    (s,d) in self.v.blocked or (s,self.v.previous.get(d)) in self.v.blocked):
                continue
            side = direction(model,self.v.notes.get(d,{}).get(s),self.v.panel.get(d,{}).get(s),
                             self.v.frames.get(s,{}).get(d,{}))
            if not side or side>0 and self.t.side=="short" or side<0 and self.t.side=="long":
                continue
            self.pending[s]=(side,"pa_turn",d,closes[s]*(D(".96") if side>0 else D("1.04")))

    def execute(self,d,s,task):
        if not task or task[0].model!="pa_turn" or self.t.version not in SMALL:
            return super().execute(d,s,task)
        p = task[0]
        issue = p.source.split("/")[1]
        levels = self.v.frames[s].get(issue,{})
        trigger = self.v.frames[s].get(d,{}).get(str(p.side))
        self.checks.append(dict(day=d,symbol=s,side=p.side,source=p.source,
            eight=levels.get("8"),four=levels.get("4"),trigger=trigger,filled=False))
        if not trigger:
            return
        # Доступность 1Ч приходится на начало следующей минуты.
        start = trigger["ready"]
        end = window(trigger["last"])[1]
        Experiment.execute(self,d,s,task,entry_window=(start,end))
        self.checks[-1]["filled"]=any(x["kind"]=="entry" and x["symbol"]==s for x in self.events)

    def entry_check(self,d,order,stamp):
        if self.t.version not in SMALL or order["model"]!="pa_turn":
            return "10:01"<=stamp<="10:15"
        t=self.v.frames[order["symbol"]][d][str(order["side"])]
        return order["source"].split("/")[1]<d and t["last"]<t["ready"]<=stamp<=window(t["last"])[1]
