"""H7. Решения на закрытии сигнала. В этой части нет цен и объёмов исполнения."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import log

from backtesting.adaptive_exit import Adjustment

RANKS = {"alpha":"По тикеру","volume":"Оборот","strength":"Сила к IMOEX",
         "quality":"Составной балл","past":"История группы","blend":"Балл и история"}
EXITS = {"even":"Перенос при 1R","regime":"Выход по IMOEX",
         "split":"Long IMOEX · Short 1R","inverse":"Long 1R · Short IMOEX",
         "fast":"Первая отдача 30%","wait":"Подтверждение 30%",
         "early":"Подтверждение 25%","late":"Подтверждение 35%",
         "sides":"Long подтверждение · Short 1R"}
OWNERS = {"average":"Средние","channel":"Канал","pullback":"Отбой вниз","pa_turn":"Price Action"}
STATES = {"rise":"Рост","flat":"Боковик","fall":"Снижение","stress":"Стресс"}
LIVE = ("even","regime","blend","split","wait","total")


@dataclass(frozen=True)
class Plan:
    rank: str = "alpha"
    exit: str = "even"
    slots: int = 3
    weight: int = 20
    sector: int = 3
    gate: str = "none"
    omit: str = ""


TOTAL = Plan("blend","sides",4,15,2,"history")
PLANS = {
    **{m:(v,Plan(exit=m)) for m,v in EXITS.items()},
    **{m:(v,Plan(rank=m)) for m,v in RANKS.items() if m!="alpha"},
    "two":("2 × 20%",Plan(slots=2)),
    "small":("3 × 15%",Plan(weight=15)),
    "four":("4 × 15%",Plan(slots=4,weight=15,sector=4)),
    "six":("6 × 10%",Plan(slots=6,weight=10,sector=6)),
    "oneSector":("Одна на отрасль",Plan(sector=1)),
    "twoSector":("Две на отрасль",Plan(sector=2)),
    "market":("По направлению рынка",Plan(gate="market")),
    "history":("Фильтр по истории",Plan(gate="history")),
    "total":("Сборка H7",TOTAL),
    "noRank":("H7 без приоритета",replace(TOTAL,rank="alpha")),
    "noExit":("H7 с общим переносом",replace(TOTAL,exit="even")),
    "noWait":("H7 с выходом Long по IMOEX",replace(TOTAL,exit="split")),
    "noSplit":("H7 с подтверждением для всех",replace(TOTAL,exit="wait")),
    "noSize":("H7 с 3 × 20%",replace(TOTAL,slots=3,weight=20)),
    "noSector":("H7 без отраслевого лимита",replace(TOTAL,sector=4)),
    "noGate":("H7 без фильтра",replace(TOTAL,gate="none")),
    **{"omit_"+k:("H7 без «"+name+"»",replace(TOTAL,omit=k)) for k,name in OWNERS.items()}
}


def state(x):
    if x["crisis"]:
        return "stress"
    return "rise" if x["bull"] else "fall" if x["bear"] else "flat"


def history(rows,year):
    """Срез на 1 января. Учитываем только полностью истёкшие горизонты."""
    groups = defaultdict(list)
    for r in rows:
        if r["end"] < str(year)+"-01-01":
            groups[r["owner"],r["side"],r["state"]].append(max(-3.,min(3.,r["r"])))
    return {key:(len(v),sum(v)/(20+len(v))) for key,v in groups.items()}


def score(x,owner,prior):
    side,regime = x["side"],state(x)
    n,past = prior.get((owner,side,regime),(0,0.))
    def unit(v):
        return min(1.,max(-1.,v))
    parts = dict(rs=35*unit(x["rs"]/.08),trend=20*unit(x["trend"]),
                 market=15*unit(side*x["market20"]/.06),impulse=15*unit(x["impulse"]/2),
                 gaps=-15*unit(x["gaps"]/.25))
    points = sum(parts.values())
    return dict(state=regime,n=n,estimate=past,alpha=0,volume=x["turnover"],strength=x["rs"],
                quality=points,past=past,blend=(points+100*unit(past/.25))/2,**parts)


def eligible(c,plan):
    info = c["scores"]
    if c["owner"]==plan.omit:
        return False
    if plan.gate=="history":
        return info["n"]<20 or info["estimate"]>-.1
    if plan.gate=="market":
        if c["owner"]=="pa_turn":
            return info["state"]!="stress"
        return c["side"]*c["x"]["market20"]>=-.03
    if plan.gate!="none":
        raise ValueError("Неизвестный фильтр")
    return True


def exit_rule(method,side):
    return {"split":("regime","even"),"inverse":("even","regime"),
            "sides":("wait","even")}.get(method,(method,method))[int(side<0)]


class Reversal:
    """Одно состояние на позицию. Экстремум известен только к текущему закрытию."""
    def __init__(self,case,method,index):
        self.anchor = case["levels"]["close"]
        self.start = index[case["day"]]
        self.index = index
        self.immediate = method=="fast"
        self.threshold = {"early":.25,"late":.35,"fast":.30,"wait":.30}[method]
        self.previous = False
        self.events = []

    def close(self,v):
        if v.best<v.risk-1e-8:
            return Adjustment()
        drop = 1-v.side*(v.close-v.entry)/v.best
        warn = drop>=self.threshold-1e-10
        if warn or self.previous:
            relative = v.side*log(v.close/self.anchor*self.start/self.index[v.date])
            broken = v.trend*v.side<0
            against = v.side*v.market<-.03
            sell = warn and (self.immediate or broken or self.previous and (against or relative<=-.02))
            reason = ("Восстановление" if not warn else "Первый откат" if self.immediate else
                      "Структура" if broken else "Рынок" if sell and against else
                      "Слабость" if sell else "Ждать")
            self.events.append(dict(day=v.date,close=v.close,peak=v.entry+v.side*v.best,
                best=v.best/v.risk,drop=drop,rs=relative,trend=v.trend,market=v.market,
                action=reason,exit=sell))
            self.previous = warn
            return Adjustment(exit=sell)
        return Adjustment()
