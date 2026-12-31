"""Adaptive Stop & Exit Engine. Контракт до входа и библиотека изолированных правил."""
from dataclasses import dataclass,asdict
from math import ceil,floor,isfinite
import numpy as np

STOPS = {
 "pct":"4% цены входа","atr":"2 ATR","edge":"Край 5 дней + 0,25 ATR",
 "pct36":"3,6%","pct44":"4,4%","cash":"500 ₽ на позицию","rr":"Риск от цели 3 ATR при 2 к 1",
 "atr18":"1,8 ATR","atr22":"2,2 ATR","hv":"2,5 σ за 20 дней","rv":"2,5 RMS за 10 дней",
 "local":"Экстремум сигнала","swing":"Последний фрактал 1Д","wall":"Ближайшая опора",
 "box":"Граница 20 дней","liquidity":"За диапазоном на 0,5 ATR","consolidation":"За сжатием 5 дней",
}
EXITS = {
 "base":"По сигналу стратегии","even":"К входу после 1R","relay":"После 1R → пара 8Ч",
 "give30":"Отдача 30%","profit":"Цель с парой 8Ч","atr":"Следящий стоп 2 ATR",
 "parts":"30 / 30 / 40 с 8Ч","stall":"Нет 0,5R за 5 дней",
 "even09":"К входу после 0,9R","even11":"К входу после 1,1R",
 "give27":"Отдача 27%","give33":"Отдача 33%","give50":"Отдача 50%",
 "tighten":"Сокращение отдачи по мере роста R","atr18":"Трейлинг 1,8 ATR","atr22":"Трейлинг 2,2 ATR",
 "percent":"Отступ 2%","chandelier":"Chandelier 22 дня, 3 ATR","vol":"Переменный отступ ATR",
 "ma":"Средняя 10 дней","sar":"Parabolic SAR","swing":"Стоп по фракталу 1Д",
 "sequence":"Край трёх свечей","pace":"По скорости движения","break":"Смена структуры",
 "tp":"Цель 2R","tpATR":"Цель 3 ATR","level":"Цель по преграде","band":"Цель по волатильности",
 "extension":"Расширение диапазона","trend":"Цель по структуре","dynamic":"Динамическая цель",
 "time":"Выход через 10 дней","time9":"Выход через 9 дней","time11":"Выход через 11 дней",
 "adaptive":"Срок по режиму","regime":"Смена режима","profit27":"Цель с 8Ч × 0,9","profit33":"Цель с 8Ч × 1,1"
}
INITIAL = ("pct","atr","edge")
TRAIL = ("base","even","relay","give30","profit","atr","parts","stall")
PAIRS = [(s,t) for s in INITIAL for t in TRAIL]
LIBRARY = list(dict.fromkeys([*PAIRS,*[(s,"base") for s in STOPS],*[("pct",t) for t in EXITS]]))
CONTROL = PAIRS.index(("pct","even"))


def align(x,tick,side):
    return (floor(x/tick+1e-8) if side>0 else ceil(x/tick-1e-8))*tick


def initial(code,price,qty,side,tick,x,l):
    """Известные уровни, подстановка исполненного входа без пересмотра выбранного правила."""
    if min(price,qty,tick)<=0 or side not in (-1,1):
        raise ValueError("Параметры позиции")
    a=l["atr"]
    spans=dict(pct=.04*price,pct36=.036*price,pct44=.044*price,atr=2*a,atr18=1.8*a,atr22=2.2*a,
        cash=500/qty,rr=1.5*a,hv=2.5*x["hv"]*price,rv=2.5*x["rv"]*price)
    for name,k in (("local","local"),("edge","edge"),("swing","pivot"),("wall","wall"),("box","boundary"),
                   ("liquidity","boundary"),("consolidation","edge")):
        pad=.5*a if name=="liquidity" else .25*a if name=="edge" else tick
        spans[name]=side*(price-l[k])+pad
    if x["squeeze"]>=.8:
        spans["consolidation"]=2*a
    span=max(.015*price,min(.08*price,spans[code]))
    return align(price-side*span,tick,side)


def rules(x):
    initial_code="atr" if x["atrp"]>.025 else "edge" if x["channel"] or x["pa"] else "pct"
    trail=("relay" if x["trend"]>0 and x["adx"]>=25 else "parts" if x["crisis"]
           else "stall" if x["calm"] and x["adx"]<20 else "even")
    return PAIRS.index((initial_code,trail))


def utility(r):
    clipped=np.clip(r,-3,5)
    return clipped+np.minimum(clipped,0)*.5


@dataclass(frozen=True)
class ExitPlan:
    signal: str
    side: int
    stop_code: str
    trailing: str
    stop: float
    quantity: int
    price_risk: float
    target: str
    breakeven: str
    partial: str
    full_exit: str
    research_only: bool=True


def plan(signal,side,price,lot,tick,risk_budget,capital,x,levels,choice):
    """План по справочной цене до отправки поручения. Контроль при фактическом исполнении обязателен."""
    if (side not in (-1,1) or x["side"]!=side or not 0<=choice<len(PAIRS) or
            not all(isfinite(z) and z>0 for z in (price,lot,tick,capital,risk_budget))):
        raise ValueError("Неверная конфигурация сделки")
    s,t=PAIRS[choice]
    stop=initial(s,price,lot,side,tick,x,levels)
    per_share=abs(price-stop)
    qty=max(0,floor(min(risk_budget/per_share,.2*capital/price)/lot)*lot) if stop>0 else 0
    return asdict(ExitPlan(signal,side,s,t,round(stop,8),qty,round(per_share*qty,6),
        "ATR 2/3/4 и уровень" if t=="profit" else "1R и 2R" if t=="parts" else "Нет",
        "1R" if t in ("even","relay","profit") else "Нет отдельного переноса",
        "По 30% на 1R и 2R при ≥3 лотах" if t=="parts" else "Нет",
        EXITS[t]+" · стоп, срок, выход стратегии или выбытие"))


class AdaptiveExitEngine:
    """Многовыходная регрессия ближайших соседей. Передаётся только завершённая история."""
    def __init__(self,train,features,k=None):
        self.features=tuple(features)
        self.k=k or max(25,int(len(train)**.5))
        if len(train)<self.k:
            raise ValueError("Недостаточно закрытых примеров")
        self.last=max(t["end"] for t in train)
        a=np.array([self.vector(t["x"]) for t in train],float)
        self.mean=a.mean(axis=0)
        self.scale=np.maximum(a.std(axis=0),.05)
        self.x=np.clip((a-self.mean)/self.scale,-4,4)
        self.r=np.array([t["r"][:len(PAIRS)] for t in train],float)
        self.aux=np.array([t["aux"] for t in train],float)
        self.u=utility(self.r)
        self.labels=self.u.argmax(axis=1)

    def vector(self,x):
        # Сектора и дни недели не образуют числовую шкалу.
        result=[]
        for name in self.features:
            if name in ("sector","weekday"):
                result.extend(int(x[name]==k) for k in range(8 if name=="sector" else 7))
            else:
                result.append(x[name])
        return result

    def ranked(self,day,x):
        if self.last>=day:
            raise ValueError("Будущее или пересечение границы обучения")
        v=np.array(self.vector(x),float)
        if not np.isfinite(v).all():
            raise ValueError("Неизвестные признаки")
        distance=np.square(self.x-np.clip((v-self.mean)/self.scale,-4,4)).sum(axis=1)
        return np.argsort(distance,kind="stable")

    def choose(self,day,x):
        ix=self.ranked(day,x)[:self.k]
        u,r=self.u[ix],self.r[ix]
        rule=rules(x)
        # Стоп выбирается только по исходному сопровождению.
        baseline=np.arange(0,len(PAIRS),len(TRAIL))
        def select(score):
            start=baseline[np.argmax(score[baseline])]
            return int(start+np.argmax(score[start:start+len(TRAIL)]))
        mean=u.mean(axis=0)
        model=select(mean)
        advantage=u[:,model]-u[:,rule]
        hybrid=model if advantage.mean()-.5*advantage.std()/len(ix)**.5>.15 else rule
        votes=np.bincount(self.labels[ix],minlength=len(PAIRS))
        return dict(rule=rule,ml=model,hybrid=hybrid,regression=select(r.mean(axis=0)),
                    classifier=int(votes.argmax()),expected=float(r[:,hybrid].mean()),
                    win_frequency=float((r[:,hybrid]>0).mean()),neighbors=self.k,
                    aux=self.aux[ix].mean(axis=0).tolist(),cutoff=self.last)

    def propose(self,signal,side,price,lot,tick,risk_budget,capital,x,levels):
        output=self.choose(signal.split("/")[1],x)
        return dict(selection=output,plan=plan(signal,side,price,lot,tick,risk_budget,capital,x,levels,output["hybrid"]))
