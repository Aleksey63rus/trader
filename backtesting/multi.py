"""М6–М8. Один счёт М4 с владельцем позиции и расходами только по исполненной разнице."""
from collections import deque
from decimal import Decimal as D, ROUND_FLOOR

from backtesting.m5_liquidity import limits
from backtesting.m5_seven import CASH, Dataset, MarketDay, passive, quote, touch
from backtesting.portfolio import Account, Scenario, Session
from research.m5_seven_protocol import NAMES, POLICY, Run
from research.m678_plan import MODELS, RANGES
from risk.sizing import ZERO, exposure, totals, size, lots_within
from risk.targets import FAMILY, Target, combine
from trend_models.alternatives import Features


def policy(t):
    return POLICY[t.mode if t.mode in ("cost","strict") else "base"]


class Market(Dataset):
    def __init__(self, inputs):
        source, main, payments, extra, _ = inputs
        super().__init__(source,main,payments)
        self.tapes = extra["tapes"]
        self.f = Features(self,payments,extra["context"]["index"])
        self.nine = {}
        self.schedules = {}
        for s in NAMES:
            for record in limits(source[s]):
                key = s,record["date"],"10:00"
                if not self.quotes[key].observed:
                    self.quotes[key] = self.quotes[key].model_copy(update={"available":record["low"] or 0})
            past = deque(maxlen=20)
            for d,x in sorted(self.tapes[s].items()):
                if x["early"]:
                    limit = sorted(past)[1] if len(past)==20 else 0
                    q = quote(s,dict(date=d,tape=x["early"]),x["start"],limit)
                    self.nine[s,d] = q.model_copy(update={"available":limit})
                if int(x["at_nine"])!=x["at_nine"] or x["at_nine"]<0:
                    raise ValueError("Неверный объём за 09:00")
                past.append(int(x["at_nine"]))

    def state(self,run,s,day):
        return {m:self.f.state(self,m,s,day) for m in MODELS[run.model]}

    def schedule(self,run):
        key = run.period,run.mode=="open"
        if key in self.schedules:
            return self.schedules[key]
        period = "B" if run.period=="shift" else run.period
        base = super().schedule(Run(period,"all","base","average"))
        if run.period=="shift":
            first = next(i for i,(d,_,_) in enumerate(base) if d>=RANGES["shift"][0])
            base = base[first-1:]
        result = []
        for i,(d,prices,session) in enumerate(base):
            if not i and run.period=="shift":
                session = Session(main=False,opens=d+"T10:00",closes=d+"T18:55",settles=session.settles)
            if session.main and d>="2026-03-23":
                early = key[1] and d>="2026-09-14"
                bars = {s:self.nine[s,d] for s in NAMES} if early else session.bars
                session = Session(main=True,opens=d+("T09:00" if early else "T10:00"),
                                  closes=d+"T18:55",bars=bars,dividends=session.dividends,settles=session.settles)
            result.append((d,prices,session))
        self.schedules[key] = result
        return result

    def lows(self,s,d,before=False):
        if d not in self.tapes[s]:
            return [] if before else self.rows[s][d]["tape"]["lows"]
        tape = self.tapes[s][d]
        section = tape["early" if before else "regular"]
        return section["lows"] if section else []


class PortfolioDay(MarketDay):
    def __init__(self,case,account,session,market,trial,owners,proposals):
        super().__init__(case,account,session)
        self.market,self.trial,self.owners,self.proposals = market,trial,owners,proposals
        self.bought = ZERO

    def close_signal(self,s,states,price,tick):
        p = self.a.positions.get(s)
        owner = self.owners[p.source] if p else None
        enter = sorted(m for m,x in states.items() if x=="enter")
        leave = sorted(m for m,x in states.items() if x=="exit")
        if not enter and not leave:
            return
        key = f"{s}/{self.day}"
        self.proposals[key] = (enter,leave)
        state = "exit" if owner in leave else "enter" if enter and not p else "flat"
        reason = "Решение владельца" if state=="exit" else "Переходы моделей"
        self.log("target",s,reason,source=key,models=states,owner=owner,action=state)
        if state!="flat":
            super().close_signal(s,state,price,tick)
            for order in self.a.orders.get(s,[]):
                if order.source==key:
                    order.reason=reason

    def _protect(self,early):
        d = self.day.isoformat()
        moves = []
        for s,p in self.a.positions.items():
            if s in self.exiting:
                continue
            hit = touch(self.market.lows(s,d,early),p.stop,"10:00" if early else "18:55")
            if hit:
                moves.append((hit[0],s,hit[1]))
        for stamp,s,price in sorted(moves):
            p = self.a.positions[s]
            saved = self.s
            # При пропуске открытия существующий стоп проверяется на первой наблюдаемой минуте касания.
            if not saved.bars[s].observed:
                limit = saved.bars[s].available
                if not limit:
                    self.defer_exit(s,"Нет лимита для защиты",p.source)
                    self.exiting.add(s)
                    continue
                bar = quote(s,dict(date=d,tape={"openings":{stamp:(int(price*10000),0)}}),stamp,limit)
                self.s = saved.model_copy(update={"bars":{**saved.bars,s:bar}})
            self.moment = stamp
            self.sell(s,price,"Разрыв через защиту" if price<p.stop else "Защита",p.source)
            self.s = saved

    def mark(self, *, close=False):
        # В варианте 10:00 предыдущая позиция уже могла быть закрыта в 09:00–09:59.
        if self.s.opens.hour==10 and self.day.isoformat()>="2026-09-14":
            saved = self.s
            self.s = saved.model_copy(update={"bars":{s:self.market.nine[s,self.day.isoformat()] for s in NAMES},
                                              "opens":saved.opens.replace(hour=9)})
            self._protect(True)
            self.s = saved
            for s in self.exiting:
                for order in self.a.orders.get(s,()):
                    order.eligible = saved.closes
            self.moment = "10:00"
        super().mark(close=close)
        self.turnover_limit = totals(self.a,self.a.due(),self.policy)["equity"]*D(".30")

    def protect(self, market, tag, end=None):
        if tag=="09:00":
            self._protect(True)
        self._protect(False)

    def buy(self,s,order):
        d = order.source.split("/")[1]
        enter,leave = self.proposals[order.source]
        model = enter[0]
        q = self.s.bars[s]
        a = self.a
        base = size(a,a.due(),self.policy,s,q,order,used=self.used.get(s,0))
        if not base["lots"]:
            super().buy(s,order)
            return
        # Общий риск семейства считается по текущим позициям до любой новой покупки.
        families = {FAMILY[m] for m in MODELS[self.trial.model]}
        owner = FAMILY[model]
        used = sum((exposure(p,self.policy) for p in a.positions.values()
                    if FAMILY[self.owners[p.source]]==owner), ZERO)
        equity = totals(a,a.due(),self.policy)["equity"]
        room = equity*self.policy.portfolio_pct/100/len(families)-used
        caps = {"Семейство":lots_within(room,base["lot_risk"]),
                "Оборот":lots_within(self.turnover_limit-self.bought,base["lot_cost"])}
        mode, features = self.trial.mode, self.market.f
        if mode=="volatility":
            sigma = features.sigma(s,d)
            factor = 0 if sigma is None else min(1,.02/sigma) if sigma else 1
            caps["Волатильность"] = lots_within(base["budget"]*D(str(factor)),base["lot_risk"])
        if mode=="correlation":
            correlations = [features.pair(s,t,d) for t in a.positions]
            if any(x is None or x>=.75 for x in correlations):
                caps["Корреляция"] = 0
        if mode=="half" or (mode=="regime" and features.context[d]["reduce"]):
            caps["Половинный риск"] = lots_within(base["budget"]/2,base["lot_risk"])
        targets = [Target(s,m,order.source,base["lots"] if m in enter else 0,
                          "Вход" if m in enter else "Выход",order.eligible,order.expires)
                   for m in enter+leave]
        plan = combine(s,0,targets,self.s.opens,caps)
        self.log("allocation",s,base["reason"],source=order.source,owner=model,
                 limits=base["caps"],additional=caps,plan_result=plan)
        if plan["delta"]<=0:
            reason = ", ".join(plan["limits"]) or "Нет увеличения"
            self.log("blocked",s,reason,source=order.source)
            return
        old = self.policy
        budget = (base["lot_risk"]*plan["delta"]).quantize(D(".01"),rounding=ROUND_FLOOR)
        self.policy = old.model_copy(update={"budget":budget})
        self.owners[order.source] = model
        super().buy(s,order)
        self.policy = old
        if a.positions[s].shares!=plan["delta"]*q.lot:
            raise ValueError("Исполнено не итоговое изменение")
        self.bought += a.positions[s].cost


def simulate(market,trial):
    schedule = market.schedule(trial)
    if trial.model in ("hold","cash"):
        profile = trial.mode if trial.mode in ("cost","strict") else "base"
        return passive(schedule,Run(trial.period,"all",profile,trial.model)),{}
    account = Account(cash=CASH,peak=CASH)
    owners,proposals,curve = {},{},[]
    for i in range(0,len(schedule),366):
        chunk = schedule[i:i+366]
        case = Scenario(capital=CASH,policy=policy(trial),sessions=[x[2] for x in chunk])
        for day,prices,session in chunk:
            engine = PortfolioDay(case,account,session,market,trial,owners,proposals)
            curve.append(engine.process(market,trial,day,prices))
    return curve,owners
