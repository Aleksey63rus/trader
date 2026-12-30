"""H6. Решения по закрывшимся часам и сессиям. Без доступа к будущему пути."""
from math import log

from backtesting.adaptive_exit import Adjustment

GATES = (.5, 1., 2., 3.)
STATES = {"trend":"Зарождение тренда", "impulse":"Импульс", "fade":"Затухание", "wait":"Неопределённость"}
OMIT = dict(skip05=.5, skip1=1., skip2=2., skip3=3.)
LABELS = {
    "even":"К входу после 1R", "relay":"После 1R и пара 8Ч", "give30":"Отдача 30%",
    "regime":"Выход по IMOEX", "guard":"IMOEX и относительная сила",
    "switch":"Переходы по ступеням", "combo":"Ступени и IMOEX с относительной силой",
    "skip05":"Ступени без 0,5R", "skip1":"Ступени без 1R", "skip2":"Ступени без 2R",
    "skip3":"Ступени без 3R", "trained":"Сопровождение H5-A при 4%",
}
LIVE = ("even","regime","guard","switch","combo")
ORIGINAL = ("even","relay","give30","regime")


def state(best, sessions, trend, rs, close_r, at_close_best, impulse):
    if close_r is None:
        rising = trend > 0 and rs > 0 and impulse >= .6
    else:
        if ((at_close_best >= .5 and close_r <= .5*at_close_best)
                or (close_r < 0 and (trend < 0 or rs < -.01))):
            return "fade"
        rising = trend > 0 and rs > 0 and close_r >= max(.5,.7*at_close_best)
    if rising:
        return "trend"
    return "impulse" if best >= .5*sessions else "wait"


def distance(stage, mode, best):
    """Закрепляемая часть прибыли в R. None означает сохранение прежней защиты."""
    if stage < 1:
        return -.25 if stage and mode=="fade" else None
    if mode=="trend":
        return 0.
    give = {"fade":(.30,.25,.20), "impulse":(.50,.40,.30), "wait":(1.,.60,.50)}
    return best*(1-give[mode][int(stage)-1])


class Management:
    def __init__(self, case, method, index):
        if method not in LABELS:
            raise ValueError("Неизвестное сопровождение")
        self.method = method
        self.switch = method in ("switch","combo",*OMIT)
        self.gates = [g for g in GATES if g != OMIT.get(method)]
        self.side = case["side"]
        self.start = case["day"]
        self.price = case["levels"]["close"]
        self.index = index
        x = case["x"]
        self.trend, self.rs, self.impulse = x["trend"], x["rs"], x["impulse"]
        self.last_r = self.arm = self.market = None
        self.stage = self.seen = self.day_best = 0.
        self.mode = "wait"
        self.events = []
        self.crossings = []
        self.pivot = None

    def classify(self,best,n):
        return state(best,n,self.trend,self.rs,self.last_r,self.day_best,self.impulse)

    def record(self,stamp,cause,best,price,position):
        self.events.append(dict(stamp=stamp,action=cause,stage=self.stage,state=self.mode,best=round(best,6),
            close_r=self.last_r,rs=self.rs,market=self.market,trend=self.trend,
            before=position.stop,proposed=price))

    def price_for(self,v,best):
        locked = distance(self.stage,self.mode,best)
        if locked is None:
            return None
        proposed = v.entry+v.side*locked*v.risk
        if self.mode=="trend" and self.arm and self.pivot is not None:
            proposed = v.side*max(v.side*proposed,v.side*self.pivot)
        return proposed if v.side*(proposed-v.stop)>1e-8 else None

    def hour(self,v):
        best = v.best/v.risk
        for g in GATES:
            if self.seen+1e-8 < g <= best+1e-8:
                self.crossings.append(dict(gate=g,stamp=v.stamp,best=best,state=self.classify(best,v.sessions)))
        next_stage = max((g for g in self.gates if best+1e-8>=g),default=0.)
        self.seen = best
        if not self.switch or not next_stage:
            return None
        changed = next_stage != self.stage
        if changed:
            self.stage = next_stage
            self.mode = self.classify(best,v.sessions)
            if self.stage>=1 and self.arm is None:
                self.arm = v.stamp
        if self.arm and self.mode=="trend":
            for known,level in v.pivots:
                if known>self.arm and known<=v.stamp:
                    self.pivot=level
        price = self.price_for(v,best)
        if changed or price is not None:
            self.record(v.stamp,"ступень" if changed else "перенос",best,price,v)
        return price

    def close(self,v):
        best = v.best/v.risk
        self.last_r = v.side*(v.close-v.entry)/v.risk
        self.day_best = best
        self.trend = v.side*v.trend
        self.market = v.side*v.market
        self.rs = v.side*(log(v.close/self.price)-log(self.index[v.date]/self.index[self.start]))
        old = self.mode
        self.mode = self.classify(best,v.sessions)
        stamp = v.date+" EOD"
        if self.method in ("guard","combo") and self.market < -.03:
            exit_now = self.rs <= -.01
            self.record(stamp,"выход по рынку" if exit_now else "удержание по силе",best,None,v)
            if exit_now:
                return Adjustment(exit=True)
        if not self.switch or not self.stage:
            return Adjustment()
        price = self.price_for(v,best)
        if price is not None and (v.close-price)*v.side<=0:
            # Закрытие уже прошло новый уровень. Не продавать по прошлой цене.
            self.record(stamp,"закрытие за новым уровнем",best,price,v)
            return Adjustment(exit=True)
        if self.mode!=old or price is not None:
            self.record(stamp,"переоценка",best,price,v)
        return Adjustment(stop=price)
