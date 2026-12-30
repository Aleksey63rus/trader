"""H5. Один и тот же порядок действий для минутной и часовой модели исполнения."""
from decimal import Decimal as D

from backtesting.fractal import Structural, RULES as H3
from backtesting.targets import Targets
from market_data.m5_terms import conditions
from risk.sizing import grid
from trend_models.fractal_stop import lift
from trend_models.protect import objective, protected, confirmation

RETURN = {f"give{i}":i for i in (20,30,40,50)}
RELAY = {"relay","combo","profit","union"}
RETRY = {"again","repa","refrac","either","both","union"}
TAKE = {"target","profit"}
RULES = {
    **{m:H3[m] for m in ("add","even","eight","safe8")},
    "relay":"После 1R → пара 8Ч",
    **{m:f"Отдача {v}% после 1R" for m,v in RETURN.items()},
    "combo":"После 1R → 8Ч и отдача 30%",
    "target":"Динамический TP",
    "profit":"После 1R → 8Ч и динамический TP",
    "again":"8Ч и повтор H4",
    "repa":"Повтор с Price Action",
    "refrac":"Повтор с фракталом 8Ч",
    "either":"Повтор с PA или 8Ч",
    "both":"Повтор с PA и 8Ч",
    "union":"8Ч, отдача 30% и повтор с PA или 8Ч",
}
REF = dict(add="add",even="add",eight="add",safe8="even",relay="even",
           **{m:"even" for m in RETURN},combo="relay",target="add",profit="relay",
           again="eight",repa="again",refrac="again",either="again",both="again",union="combo")


class Protection:
    record = Targets.record
    cross = Targets.cross
    reduce = Targets.reduce
    panel = False

    def __init__(self, v, tape, t):
        if t.version not in RULES:
            raise ValueError("Неизвестное правило H5")
        super().__init__(v,tape,t)
        self.has_targets = self.rule in TAKE
        self.armed, self.levels, self.requested = {}, {}, {}
        self.watchlist, self.parents = {}, {}

    def stop_frame(self):
        if self.rule in RELAY or self.rule in RETRY:
            return 8
        return super().stop_frame()

    def paired(self):
        return True

    def apply_change(self,d,p,tag,event):
        if self.rule in RELAY:
            stamp = self.armed.get(p.source)
            if not stamp or event.known<=stamp:
                return False
        return super().apply_change(d,p,tag,event)

    def execute(self,d,s,task):
        self.current_day = d
        super().execute(d,s,task)

    def advance(self,p,tracker,bar,atr):
        if self.rule not in RELAY and self.rule not in RETURN:
            return super().advance(p,tracker,bar,atr) if self.rule in ("even","safe8") else False
        px = bar[2] if p.side>0 else bar[3]
        if (px-float(tracker.best))*p.side<=0:
            return False
        tracker.best = D(str(px))
        give = RETURN.get(self.rule,30 if self.rule in ("combo","union") else 100)
        level = protected(tracker.price,tracker.best,tracker.risk,p.side,p.tick,give)
        if level is not None and p.source not in self.armed:
            self.armed[p.source] = self.current_day+" "+bar[0]
            self.record(p,self.current_day,bar[0],"arm",best=str(tracker.best),risk=str(tracker.risk),
                        entry=str(tracker.price),give=give,tick=str(p.tick))
        return lift(p,level)

    def fill(self,d,p,part,entry,why):
        super().fill(d,p,part,entry,why)
        if entry and self.has_targets:
            self.levels[p.source] = []
            self.plan_target(p,p.source.split("/")[1],d,part["time"])
        if (not entry and not p.quantity and p.side>0 and self.rule in RETRY and
                why=="Защита" and p.source not in self.parents and p.model in ("channel","average")):
            self.watchlist[p.symbol] = dict(source=p.source,owner=p.model,day=d,pa=None,fractal=None)

    def plan_target(self,p,asof,d,tag,close=None):
        if self.requested.get(p.source):
            return
        snap = self.v.context.get((p.symbol,asof))
        tracker = self.track[p.symbol]
        line,mult,cap = objective(snap,tracker.price,tracker.risk,p.side,p.tick)
        queue = self.levels[p.source]
        if close is not None and (not line or (line-close)*p.side<=0 or queue and queue[0][0]==float(line)):
            return
        self.levels[p.source] = [(float(line),p.quantity,1)] if line else []
        self.record(p,d,tag,"plan",asof=asof,entry=str(tracker.price),risk=str(tracker.risk),
                    tick=str(p.tick),qty=p.quantity,levels=[[str(line),p.quantity]] if line else [],
                    atr=str(snap.atr) if snap and snap.atr is not None else None, multiple=mult,
                    trend=snap.trend if snap else None,cap=str(cap) if cap is not None else None,
                    close=str(close) if close is not None else None,skip=None if line else "Нет цели")

    def decide(self,d,closes):
        super().decide(d,closes)
        if d not in self.v.main:
            return
        if self.panel:
            closes = self.v.prices[d]
        if self.has_targets:
            for s,p in self.book.items():
                if s in closes and s not in self.exit and (not self.panel or (s,d) not in self.ratios):
                    self.plan_target(p,d,d,"",closes[s])
        for s,watch in list(self.watchlist.items()):
            self.reconsider(d,s,watch,closes)

    def reconsider(self,d,s,w,closes):
        v,day = self.v,w["day"]
        age = v.number[d]-v.number[day]
        current = v.orders.get(d,{}).get(s,{}) if self.panel else self.long.get(d,{}).get(s,{})
        edge = D(str(v.rows[s][day]["high"]))
        terms = self.tape.terms.get((s,d)) if self.panel else conditions(s,d)
        reason = candidate = None
        if age>5:
            reason = "Истекли пять сессий"
        elif s in self.book or s in self.pending:
            reason = "Штатный сигнал"
        elif w["owner"] in current.get("exits",()):
            reason = "Выход стратегии"
        elif not self.guard.factor:
            reason = "Пауза"
        elif (s,d) in v.blocked:
            reason = "Корпоративное событие"
        elif self.panel and (not terms or not v.eligible(s,d) or not v.member(s,d)
                or v.segments[s].get(d)!=v.segments[s].get(day)
                or any(v.issuer.get(q,q)==v.issuer.get(s,s) for q in self.book.keys() | self.pending.keys())):
            reason = "Состав, эмитент или разрыв"
        elif age>0 and s in closes:
            snap = v.context.get((s,d))
            if snap and snap.pa and snap.pa>day and not w["pa"]:
                w["pa"] = d
            for _,event in v.levels[s,8].get((d,1),()):
                if event.center[:10]>day and event.known[:10]<=d and not w["fractal"]:
                    w["fractal"] = event.known
            if closes[s]>edge:
                if confirmation(self.rule,w["pa"],w["fractal"]):
                    candidate = s+"/"+d
                    self.pending[s] = (1,w["owner"],d,grid(closes[s]*D(".96"),terms[1],up=False))
                    self.parents[candidate] = w["source"]
                    reason = "Повтор"
                else:
                    w.setdefault("breakout",d)
        if reason:
            self.log.append(dict(kind="retry",symbol=s,day=d,time="",source=w["source"],side=1,
                candidate=candidate,elapsed=age,reason=reason,edge=str(edge),pa=w["pa"],fractal=w["fractal"],
                first=w.get("breakout"),origin=day,close=str(closes[s]) if s in closes else None))
            del self.watchlist[s]


class Minute(Protection,Structural):
    pass
