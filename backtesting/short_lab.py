"""Сравнение нового сигнала с теми же покупками и старым зеркальным шортом."""
from datetime import datetime, timedelta
from decimal import Decimal as D
from functools import lru_cache

from backtesting.borrow import Account, Venue
from backtesting.continuity import CASH
from market_data.moex_hours import hours
from research.short_lab_plan import NAMES, SPAN
from risk.recovery import Recovery
from trend_models.pullback import accepts, opportunities


class Steps(Recovery):
    """Переход с четверти на половину риска после десяти основных сессий."""
    def __init__(self):
        super().__init__(10, CASH)
        self.ramp = 0

    def observe(self, equity, flat, *, count=False):
        before = self.status
        status = super().observe(equity, flat, count=count)
        if status != "reduced" or before != "reduced":
            self.ramp = 0
        elif count:
            self.ramp += 1
        return status

    @property
    def factor(self):
        if self.status == "reduced" and self.ramp < 10:
            return D(".25")
        return super().factor


@lru_cache(maxsize=4096)
def cover_time(day):
    end = hours(day, primary=True).end
    clock = datetime.strptime(end, "%H:%M") - timedelta(minutes=15)
    return clock.strftime("%H:%M")


class Market(Venue):
    periods = SPAN

    def __init__(self, inputs):
        super().__init__(inputs)
        index = inputs[3]["context"]["index"]
        days = sorted(self.main)
        self.number = {day:i for i,day in enumerate(days)}
        self.patterns = {}
        for symbol in NAMES:
            ex = {d for d,rights in self.cashflows.items()
                  if any(x.symbol == symbol for x in rights.values())}
            for item in opportunities(days, self.rows[symbol], index, ex):
                self.patterns[symbol, item["day"]] = dict(symbol=symbol, **item)
        self.actions_cache = {}

    def actions(self, t, side):
        rule = "long" if side > 0 else t.name
        key = (rule, t.omit)
        if key in self.actions_cache:
            return self.actions_cache[key]
        if side > 0 or rule == "mirror":
            base = super().actions(t,side)
            out = {d:{s:x for s,x in items.items() if s != t.omit} for d,items in base.items()}
        else:
            out = {}
            for (symbol,day), item in self.patterns.items():
                if symbol != t.omit and accepts(item, rule):
                    out.setdefault(day,{})[symbol] = dict(action="buy", owner="pullback", exits=[])
        self.actions_cache[key] = out
        return out


class Experiment(Account):
    def __init__(self, venue, tape, t):
        super().__init__(venue,tape,t)
        self.guard = Steps() if t.guard=="step" else Recovery(
            {"lock":None, "wait20":20, "wait60":60}[t.guard], CASH)
        self.due = {}
        self.factor = self.guard.factor

    def plan(self, d, session, paused):
        self.factor = self.guard.factor
        return super().plan(d,session,paused)

    def decide(self, d, closes):
        super().decide(d,closes)
        for s,p in self.book.items():
            if p.model == "pullback" and s in closes:
                issue = p.source.split("/")[1]
                high = self.v.patterns[s,issue]["high"]
                if closes[s] >= D(str(high)):
                    self.exit.setdefault(s, "Сигнал")

    def fill(self, d, p, part, entry, why):
        if entry and p.model == "pullback" and not p.quantity:
            self.due[p.symbol] = self.v.number[d] + self.t.horizon
        super().fill(d,p,part,entry,why)
        if not p.quantity:
            self.due.pop(p.symbol,None)

    def execute(self, d, s, task, **execution):
        pos = task[0] if task else self.book[s]
        deadline = None
        if pos.model == "pullback":
            now = self.v.number[d]
            due = now + self.t.horizon if task else self.due[s]
            if now >= due:
                deadline = cover_time(d) if now == due else "00:00"
        super().execute(d,s,task,cover_from=deadline,**execution)
        if deadline and s in self.book:
            # Даже при полном отсутствии минут после планового времени выкуп остаётся обязательным.
            self.exit.setdefault(s,"Срок")

    def tick(self, d, closes, session):
        before = self.guard.resumes
        row = super().tick(d,closes,session)
        row.update(stage=self.guard.status, factor=str(self.factor) if session.main else None,
                   resumed=before != self.guard.resumes)
        return row
