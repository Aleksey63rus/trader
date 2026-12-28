"""Общий счёт М7. Переиспользуются календарь, расчёты, защита и исполнения принятого М5."""
from datetime import datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

from backtesting.continuity import CASH, History, Replay
from market_data.m5_terms import SCALE, conditions
from research.blend_plan import MODELS, PERIODS
from risk.blend import signals, weights, modifier
from risk.recovery import Recovery
from risk.sizing import ZERO, exposure, grid, lots_within, size, LIMITS
from risk.targets import FAMILY, Target, combine
from trend_models.alternatives import regime


def shortlist(ranked, names):
    """Пересмотр после исключения бумаги проходит до отбора тройки."""
    held, result = set(), {}
    for row in ranked:
        eligible = [s for s in row["eligible"] if s in names]
        if len(eligible)<4:
            continue
        selected = set(eligible[:3])
        for s in held | selected:
            result[s,row["day"]] = "enter" if s in selected else "exit"
        held = selected
    return result


class Market(History):
    periods = PERIODS

    def __init__(self, inputs):
        super().__init__(inputs)
        self.primary = regime(inputs[3]["context"]["index"],[d for d in self.days if d in self.main])
        self.ranked = {}

    def decisions(self,t,s,day):
        if t.names not in self.ranked:
            self.ranked[t.names] = shortlist(self.f.ranked,t.names)
        window = t.mode if t.mode in ("short","long") else "base"
        for model in MODELS[t.model]:
            if model=="strength":
                state = self.ranked[t.names].get((s,day),"flat")
            elif model=="mean":
                state = self.f.mean[s].get(day,"unknown")
            else:
                state = self.signals[s][model,window].get(day,"unknown")
            yield model,state


class Joint(Replay):
    def __init__(self,market,tape,trial):
        super().__init__(market,tape,trial,models=MODELS[trial.model])
        # Профиль расходов или доли объёма сам по себе не меняет правило просадки.
        self.guard = Recovery(None,CASH)
        self.allocation = weights(self.models, trial.mode)
        self.names = trial.names
        self.votes = {}

    def decisions(self,d,closes):
        if self.passive or not self.models:
            return
        for s,cl in sorted(closes.items()):
            if s not in self.names:
                continue
            states = list(self.market.decisions(self.t,s,d))
            if not any(v in ("enter","exit") for _,v in states):
                continue
            joint = signals(states,self.owners.get(s),confirm=self.t.mode=="confirm",
                            reverse=self.t.mode=="reverse")
            action = joint["action"]
            existing = self.pending.get(s)
            if action=="sell":
                self.pending.setdefault(s,("sell","Сигнал",d,None))
            elif action in ("confirm","conflict"):
                self.log.append(dict(kind="blocked",symbol=s,time="D",
                             reason="Конфликт" if action=="conflict" else "Нет второго подтверждения"))
            elif action=="buy":
                self.pending[s] = ("buy",joint["owner"],d,grid(cl*D(".96"),conditions(s,d)[1]))
                self.votes[s,d] = joint["eligible"]
            self.log.append(dict(kind="vote",symbol=s,time="D",states=dict(states),
                                 protective=bool(existing and existing[1]=="Защита"),**joint))

    def plan(self,d,s,item,q):
        if self.passive:
            return super().plan(d,s,item,q)
        _,owner,issued,stop = item
        account = self.book
        event = dict(kind="budget",time="10:00",symbol=s,source=issued,model=owner,
                     lots=0,requested=0,caps={},reason="",votes=self.votes[s,issued])
        self.log.append(event)
        def blocked(reason):
            event["reason"] = reason
            return 0,None,reason
        if not q.observed:
            return blocked("Нет открытия")
        if not self.guard.factor:
            return blocked("Пауза")
        if q.open<=stop:
            return blocked("Открытие ниже защиты")

        # До поступления объёма этой минуты доступны только цена открытия и прошлые данные.
        equity = self.balance()["equity"]
        pct = self.policy.trade_pct / 100
        allowance = equity*self.policy.portfolio_pct/100*self.allocation[FAMILY[owner]]
        occupied = sum((exposure(p,self.policy) for k,p in account.positions.items()
                       if FAMILY[self.owners[k]]==FAMILY[owner]),ZERO)
        room = max(ZERO,allowance-occupied)
        mode = getattr(self.t,"extra_filter",self.t.mode)
        factor, rule = modifier(self.market.f,self.market.primary,mode,s,issued,account.positions)
        ceiling = grid(q.open*D("1.005"),q.tick)
        bar = q.model_copy(update={"open":ceiling})
        order = SimpleNamespace(stop=grid(stop,q.tick),target=None,close_below=None)
        # Остановка покупок уже проверена по точной величине просадки в Recovery.
        policy = self.policy.model_copy(update={"drawdown_pct":D(100)})
        proposal = size(account,account.due(),policy,s,bar,order)
        event.update(family=FAMILY[owner],family_room=room,factor=factor,rule=rule,
                     equity=equity,opening=q.open,stop=order.stop)
        if not proposal["caps"]:
            return blocked(proposal["reason"])
        unit = proposal["lot_risk"]
        caps = {LIMITS[k]:n for k,n in proposal["caps"].items()}
        caps["Семейство"] = lots_within(room,unit)
        caps["Оборот"] = lots_within(self.budget-self.spent,proposal["lot_cost"])
        if rule:
            caps[rule] = lots_within(equity*pct*factor,unit)
        requested = proposal["caps"]["budget"]
        known = datetime.fromisoformat(issued)+timedelta(days=1,minutes=15)
        expiry = datetime.fromisoformat(issued)+timedelta(days=2)
        targets = [Target(s,m,f"{m}/{s}/{issued}",requested,"Вход",known,expiry) for m in event["votes"]]
        choice = combine(s,0,targets,datetime.fromisoformat(d+"T10:00"),caps)
        lots = choice["delta"]
        if choice["excluded"] or lots!=min(caps.values()):
            raise ValueError("Срок выпуска или количество лотов изменились")
        tight = [k for k,n in caps.items() if n==lots]
        reason = ", ".join(tight)
        event.update(caps=caps,lots=lots,requested=requested,lot_risk=unit,reason=reason,
                     limited=choice["limits"],targets=choice["votes"],risk=unit*lots)
        if lots*unit>room or lots*unit>equity*pct*factor or lots>proposal["lots"]:
            raise ArithmeticError("Превышение лимита риска")
        return lots*q.lot,proposal["entry"],reason

    def execute(self,d,s,request):
        p = self.book.positions.get(s)
        if p and not self.passive:
            lows = self.market.lows(s,d,True) or self.market.lows(s,d)
            if lows and D(lows[0][1])/SCALE<p.stop:
                self.log.append(dict(kind="gap",time=lows[0][0],symbol=s,stop=p.stop,open=D(lows[0][1])/SCALE,
                                     quantity=p.shares,model=self.owners[s]))
        super().execute(d,s,request)

    def step(self,d,prices,sess):
        row = super().step(d,prices,sess)
        row["owners"] = dict(self.owners)
        return row


def run_trial(market,tape,t):
    sim = Joint(market,tape,t)
    return [sim.step(*entry) for entry in market.schedule(t)]
