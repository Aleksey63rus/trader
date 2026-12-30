"""H4. Симуляция выхода по цели, дробления позиции и однократной попытки возврата."""
from decimal import Decimal as D

from backtesting.fractal import Structural, RULES as PREVIOUS
from market_data.m5_terms import conditions
from risk.sizing import grid
from trend_models.targets import targets, interval

CONTROL = ("add","even","four","eight")
FIXED = ("tp1","tp2","tp3","tp5","fib1272","fib1618")
PART = ("split","pieces","mix","again_parts")
ADAPT = ("adaptive","mix")
RETRY = {"again":"eight","again_parts":"pieces"}
RULES = {
    **{m:PREVIOUS[m] for m in CONTROL},
    **{"tp"+str(n):f"Вся позиция при {n}R" for n in (1,2,3,5)},
    "fib1272":"Фибоначчи 127,2%", "fib1618":"Фибоначчи 161,8%",
    "split":"30 / 30 / 40 с исходным стопом", "pieces":"30 / 30 / 40 и 8Ч",
    "adaptive":"Стоп 8Ч → 1Д / 4Ч / 2Ч", "mix":"30 / 30 / 40 и смена интервала",
    "again":"8Ч с повторным входом", "again_parts":"30 / 30 / 40, 8Ч и повторный вход",
}
EXTRA = ("add","even","eight","tp2","fib1618","pieces","adaptive","mix",*RETRY)


class Targets(Structural):
    def __init__(self,v,tape,t):
        if t.version not in RULES:
            raise ValueError("Неизвестный вариант")
        super().__init__(v,tape,t)
        self.has_targets = self.rule in FIXED+PART
        self.levels, self.requested = {}, {}
        self.frame, self.last_best = {}, {}
        self.retest, self.parents = {}, {}

    def paired(self):
        return True

    def record(self,p,d,tag,kind,**extra):
        self.log.append(dict(source=p.source,day=d,time=tag,symbol=p.symbol,side=p.side,kind=kind,**extra))

    def fill(self,d,p,part,entry,why):
        super().fill(d,p,part,entry,why)
        src = p.source
        if not entry:
            if (self.rule in RETRY and why=="Защита" and not p.quantity and src not in self.parents
                    and p.side>0 and p.model in ("channel","average")):
                # Сигнал оценивается в decide лишь со следующего торгового дня.
                self.retest[p.symbol] = (src,p.model,d)
            return
        if self.rule in ADAPT:
            self.last_best[src] = self.v.number[d]
            self.frame[src] = 8
        if not self.has_targets:
            return
        track = self.track[p.symbol]
        leg = None
        if self.rule.startswith("fib"):
            leg = self.v.swings[p.symbol].get((src.split("/")[1],p.side))
        lines, problem = targets(self.rule,track.price,track.risk,track.qty,p.lot,p.tick,p.side,leg)
        self.levels[src] = [(float(x),n,i) for i,(x,n) in enumerate(lines,1)]
        self.record(p,d,part["time"],"plan",entry=str(track.price),risk=str(track.risk),qty=p.quantity,
                    lot=p.lot,tick=str(p.tick),levels=[[str(x),n] for x,n in lines],skip=problem,
                    leg=[leg.start,leg.end,str(leg.origin),str(leg.peak),str(leg.extreme)] if leg else None)

    def cross(self,d,p,bar):
        queue = self.levels[p.source]
        if not queue:
            return False
        extreme = bar[2] if p.side>0 else bar[3]
        crossed = False
        while queue and p.side*(extreme-queue[0][0])>=0:
            level,n,i = queue.pop(0)
            self.requested[p.source] = self.requested.get(p.source,0)+n
            self.record(p,d,bar[0],"target",number=i,price=level,qty=n,extreme=extreme)
            crossed = True
        return crossed

    def reduce(self,d,p,bar):
        if (D(str(bar[1]))-p.stop)*p.side<=0:
            return
        qty = self.requested[p.source]
        if qty>p.quantity:
            raise ValueError("Объём фиксации больше остатка")
        sold = self.sell(d,p,bar,qty,"Часть" if self.rule in PART else "Тейк-профит")
        self.requested[p.source] -= sold

    def scheduled(self,d,p):
        if self.rule in CONTROL:
            return super().scheduled(d,p)
        if self.rule in FIXED or self.rule=="split":
            return ()
        size = self.frame.get(p.source,8)
        return self.v.levels[p.symbol,size].get((d,p.side),())

    def advance(self,p,tracker,bar,atr):
        if self.rule=="even":
            return super().advance(p,tracker,bar,atr)
        if self.rule in ADAPT:
            value = bar[2] if p.side>0 else bar[3]
            if (value-float(tracker.best))*p.side>0:
                tracker.best = D(str(value))
                self.last_best[p.source] = self.session_number
        return False

    def execute(self,d,s,task):
        if self.rule in ADAPT:
            self.session_number = self.v.number[d]
        super().execute(d,s,task)

    def decide(self,d,closes):
        super().decide(d,closes)
        if d not in self.v.main:
            return
        if self.rule in ADAPT:
            for s,p in self.book.items():
                if s in self.exit:
                    continue
                track = self.track[s]
                prev = self.frame[p.source]
                stale = self.v.number[d]-self.last_best[p.source]
                reached = (track.best-track.price)*p.side/track.risk
                trend = self.v.trend[s][d]
                note = self.v.notes.get(d,{}).get(s)
                reverse = bool(note and note["pa"] and not note["excluded"] and note["side"]==-p.side)
                new = interval(prev,p.side,reached,trend,stale,reverse)
                if new!=prev:
                    self.frame[p.source] = new
                    self.record(p,d,"","switch",old=prev,new=new,stale=stale,r=float(reached),
                                trend=trend,pa=reverse)
        if self.rule in RETRY:
            self.retry(d,closes)

    def retry(self,d,closes):
        for s,(origin,owner,day) in list(self.retest.items()):
            elapsed = self.v.number[d]-self.v.number[day]
            current = self.long.get(d,{}).get(s,{})
            reason = None
            if elapsed>5:
                reason = "Истекли пять сессий"
            elif s in self.book or s in self.pending:
                reason = "Штатный сигнал"
            elif owner in current.get("exits",()):
                reason = "Выход стратегии"
            elif not self.guard.factor:
                reason = "Пауза"
            elif (s,d) in self.v.blocked:
                reason = "Корпоративное событие"
            elif elapsed>0 and s in closes:
                edge = D(str(self.v.rows[s][day]["high"]))
                if closes[s]>edge:
                    stop = grid(closes[s]*D(".96"),conditions(s,d)[1],up=False)
                    self.pending[s] = (1,owner,d,stop)
                    self.parents[s+"/"+d] = origin
                    reason = "Повтор"
            if reason:
                self.log.append(dict(kind="retry",symbol=s,day=d,time="",source=origin,side=1,
                    candidate=s+"/"+d if reason=="Повтор" else None,elapsed=elapsed,reason=reason,
                    edge=str(self.v.rows[s][day]["high"])))
                del self.retest[s]
