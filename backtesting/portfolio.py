"""М4. Хронологическая обработка одного учебного счёта, без брокера и ввода-вывода."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import Field, model_validator

from risk.sizing import (
    D, ZERO, Code, Inventory, Model, Money, Policy, Position, Price, Protection, Quote,
    capacity, charge, exposure, grid, market_problem, money, price_for, proceeds, size, totals, value,
)
from trend_models.rules import MODELS, boundary, combine

VERSION = "m4-v1"
Vote = Literal["enter", "exit", "hold", "flat", "unknown"]


class Signal(Protection):
    votes: dict[str, Vote]
    ready: datetime | None = None
    delay_minutes: int | None = Field(default=None, ge=0, le=10080, strict=True)
    priority: int = Field(default=100, ge=0, le=1000, strict=True)

    @model_validator(mode="after")
    def models(self):
        if self.votes.keys() != MODELS.keys():
            raise ValueError("Нужны три состояния М3")
        return self

    def decision(self):
        summary = combine({k: dict(state=v, active=None if v == "unknown" else v in ("enter", "hold"))
                           for k, v in self.votes.items()})
        if "exit" in self.votes.values():
            return "sell", "Приоритет выхода М3"
        if summary["status"] == "aligned" and summary["entries"]:
            return "buy", "Один вход группы М3"
        return "skip", ("Удержание без добавления" if summary["status"] == "aligned"
                        else summary["explanation"])


class Bar(Quote):
    high: Price | None = None
    low: Price | None = None
    close: Price | None = None

    @property
    def observed(self):
        # Сигнал о нарушении защиты нужен и при неизвестном лоте или объёме.
        return self.fresh and self.trading and self.open is not None

    @model_validator(mode="after")
    def consistent(self):
        if self.observed:
            if None in (self.low, self.high, self.close):
                raise ValueError("Нужна полная свеча")
            if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
                raise ValueError("Неверный диапазон свечи")
            if self.tick and any(x % self.tick for x in (self.high, self.low, self.close)):
                raise ValueError("Свеча вне шага цены")
        return self


class Dividend(Model):
    symbol: Code
    per_share: Price


class Session(Model):
    opens: datetime
    closes: datetime
    settles: date
    main: bool = True
    bars: dict[Code, Bar] = Field(default_factory=dict, max_length=50)
    signals: dict[Code, Signal] = Field(default_factory=dict, max_length=50)
    splits: dict[Code, int] = Field(default_factory=dict, max_length=50)
    dividends: dict[Code, Dividend] = Field(default_factory=dict, max_length=50)
    credits: list[Code] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def schedule(self):
        if self.opens.tzinfo or self.closes.tzinfo or self.opens.date() != self.closes.date():
            raise ValueError("Укажите одну дату и местное время МСК")
        if self.opens >= self.closes or self.settles <= self.opens.date():
            raise ValueError("Нарушен порядок открытия, закрытия и расчётов")
        for symbol, signal in self.signals.items():
            if signal.ready and (signal.ready.tzinfo or signal.ready < self.closes):
                raise ValueError("Решение не может быть готово до закрытия")
            bar = self.bars.get(symbol)
            if not self.main or not bar or not bar.observed or not bar.close:
                raise ValueError("Для сигнала нужна закрытая основная свеча")
        for symbol, factor in self.splits.items():
            if (not 2 <= factor <= 1000 or symbol not in self.bars
                    or not self.bars[symbol].tick or not self.bars[symbol].lot):
                raise ValueError("Для дробления нужны множитель, новый лот и шаг")
        if any(item.symbol in self.splits for item in self.dividends.values()):
            raise ValueError("Не определена база дивиденда в день дробления")
        return self


class Scenario(Model):
    capital: Money = Field(default=D(100000), gt=0)
    policy: Policy = Field(default_factory=Policy)
    sessions: list[Session] = Field(min_length=1, max_length=366)

    @model_validator(mode="after")
    def timeline(self):
        days = [s.opens.date() for s in self.sessions]
        if days != sorted(set(days)):
            raise ValueError("Сессии должны идти по возрастанию без повторов")
        return self


class Order(Protection):
    action: Literal["buy", "sell", "skip"]
    reason: str
    source: str
    ready: datetime
    eligible: datetime
    expires: datetime | None = None
    priority: int
    forced: bool = False


class Receivable(Model):
    symbol: str
    amount: Money
    settle: date


class Account(Inventory):
    sales: list[Receivable] = Field(default_factory=list)
    rights: dict[str, Money] = Field(default_factory=dict)
    paid: list[str] = Field(default_factory=list)
    orders: dict[str, list[Order]] = Field(default_factory=dict)
    realized: D = ZERO
    income: D = ZERO
    fees: D = ZERO
    friction: D = ZERO

    def due(self):
        return sum((x.amount for x in self.sales), ZERO) + sum(self.rights.values(), ZERO)


class Day(Model):
    day: date
    account: Account
    summary: dict
    events: list[dict]


def adjusted(rule: Protection, factor: int, tick: D):
    for key in ("stop", "target", "close_below"):
        level = getattr(rule, key)
        if level is not None:
            new = grid(level / factor, tick, up=key == "target")
            if new <= 0:
                raise ValueError("После дробления уровень меньше шага")
            setattr(rule, key, new)


class SessionEngine:
    def __init__(self, case: Scenario, account: Account, session: Session):
        self.case, self.a, self.s = case, account, session
        self.day = session.opens.date()
        self.policy = case.policy
        self.events = []
        self.used = {}
        self.exiting = set()

    def log(self, kind, symbol, reason, **details):
        a = self.a
        self.events.append(dict(kind=kind, symbol=symbol, reason=reason, cash=a.cash, due=a.due(),
                                shares={k: v.shares for k, v in sorted(a.positions.items())}, **details))

    def balances(self):
        a = self.a
        for sale in a.sales.copy():
            if sale.settle <= self.day:
                a.sales.remove(sale)
                a.cash += sale.amount
                self.log("settle", sale.symbol, "Расчёт продажи", amount=sale.amount)
        # Права на утро заданы учебным календарём по остатку прошлого закрытия.
        for key, item in sorted(self.s.dividends.items()):
            if key in a.rights or key in a.paid:
                raise ValueError("Повтор регистрации права")
            p = a.positions.get(item.symbol)
            amount = money((p.shares if p else 0) * item.per_share)
            a.rights[key] = amount
            a.income += amount
            self.log("right", item.symbol, "Право на дивиденд", amount=amount, reference=key)
        for key in sorted(self.s.credits):
            if key not in a.rights:
                raise ValueError("Нет непогашенного права")
            amount = a.rights.pop(key)
            a.cash += amount
            a.paid.append(key)
            self.log("credit", key, "Подтверждена выплата", amount=amount)
        for symbol, factor in sorted(self.s.splits.items()):
            q = self.s.bars[symbol]
            p = a.positions.get(symbol)
            if p:
                p.shares *= factor
                p.mark /= factor
                p.lot, p.tick = q.lot, q.tick
                adjusted(p, factor, q.tick)
            for order in a.orders.get(symbol, []):
                adjusted(order, factor, q.tick)
            self.log("split", symbol, f"Дробление ×{factor}", stop=p.stop if p else None)

    def mark(self, *, close=False):
        for symbol, p in sorted(self.a.positions.items()):
            q = self.s.bars.get(symbol)
            if not self.s.main:
                continue
            problem = market_problem(q)
            p.stale = bool(problem)
            if problem:
                if not close:
                    self.log("warning", symbol, problem + ". Позиция сохранена", stop=p.stop)
                continue
            p.mark = q.close if close else q.open
            p.marked = self.day.isoformat()
            p.lot, p.tick = q.lot, q.tick
            for name in ("issuer", "sector", "group"):
                if getattr(q, name):
                    setattr(p, name, getattr(q, name))
                else:
                    p.stale = True

    def defer_exit(self, symbol, reason, source, *, after_close=False):
        start = self.s.closes if after_close else self.s.opens
        wait = self.policy.delay_minutes if after_close else 0
        self.a.orders[symbol] = [Order(action="sell", forced=True, priority=0, reason=reason,
                                       source=source, ready=start, eligible=start + timedelta(minutes=wait))]
        self.log("pending", symbol, reason, source=source)

    def sell(self, symbol, reference, reason, source, *, alternative=None):
        a, q = self.a, self.s.bars.get(symbol)
        p = a.positions[symbol]
        self.exiting.add(symbol)
        problem = market_problem(q)
        if problem:
            self.defer_exit(symbol, "Выход ожидает торгов. " + problem, source)
            return
        unit, old_shares = q.lot, p.shares
        room = capacity(q, self.policy) - self.used.get(symbol, 0)
        lots = min(room, old_shares) // unit
        price = price_for(reference, q.tick, self.policy)
        net = proceeds(price, unit, self.policy)
        if lots <= 0 or not q.floor <= price <= q.ceiling or net <= 0:
            why = "Нет доступного лота" if lots <= 0 else "Цена выхода недоступна"
            self.defer_exit(symbol, why, source)
            return
        quantity = lots * unit
        basis = money(p.cost * quantity / old_shares)
        amount = net * lots
        pnl = amount - basis
        fee = charge(price, unit, self.policy) * lots
        self.used[symbol] = self.used.get(symbol, 0) + quantity
        a.fees += fee
        a.friction += money((reference - price) * quantity)
        a.realized += pnl
        a.sales.append(Receivable(symbol=symbol, amount=amount, settle=self.s.settles))
        p.cost -= basis
        p.shares -= quantity
        if not p.shares:
            del a.positions[symbol]
        best = None
        if alternative is not None:
            alt = price_for(alternative, q.tick, self.policy)
            if q.floor <= alt <= q.ceiling:
                best = proceeds(alt, unit, self.policy) * lots - basis
        self.log("sell", symbol, reason, price=price, quantity=quantity, amount=amount, fee=fee,
                 pnl=pnl, ambiguous=alternative is not None, upper=best, source=source, entry_source=p.source,
                 settles=self.s.settles.isoformat())
        if p.shares:
            self.defer_exit(symbol, "Остаток после частичного выхода", source)
        else:
            a.orders.pop(symbol, None)

    def buy(self, symbol, order):
        q, a = self.s.bars.get(symbol), self.a
        plan = size(a, a.due(), self.policy, symbol, q, order, used=self.used.get(symbol, 0))
        if not plan["lots"]:
            self.log("blocked", symbol, plan["reason"], plan=plan, source=order.source)
            if not q or not q.trading:
                a.orders.setdefault(symbol, []).insert(0, order)
            return
        self.used[symbol] = self.used.get(symbol, 0) + plan["shares"]
        a.cash -= plan["cost"]
        a.fees += plan["fee_in"]
        a.friction += money((plan["entry"] - q.open) * plan["shares"])
        a.positions[symbol] = Position(issuer=q.issuer, sector=q.sector, group=q.group, tick=q.tick,
                                       lot=q.lot, shares=plan["shares"], cost=plan["cost"], mark=q.open,
                                       marked=self.day.isoformat(), stop=order.stop, source=order.source,
                                       target=order.target, close_below=order.close_below)
        self.log("buy", symbol, order.reason, quantity=plan["shares"], price=plan["entry"],
                 amount=plan["cost"], fee=plan["fee_in"], plan=plan, source=order.source)

    def expire(self):
        # Срок новой идеи берём из М3. Остановка торгов и задержки его не продлевают.
        for symbol, queue in sorted(self.a.orders.items()):
            kept = []
            for order in queue:
                if order.expires and order.expires <= self.s.opens:
                    self.log("expired", symbol, "Истёк срок входа М3", source=order.source,
                             expires=order.expires.isoformat())
                else:
                    kept.append(order)
            if kept:
                self.a.orders[symbol] = kept
            else:
                del self.a.orders[symbol]

    def opening(self):
        a = self.a
        buys = []
        for symbol in sorted(a.orders.keys() | a.positions.keys()):
            queue = a.orders.get(symbol, [])
            ready = [i for i, order in enumerate(queue) if order.eligible < self.s.opens]
            order = None
            if ready:
                # Новое готовое решение заменяет более старые в порядке выпуска.
                i = ready[-1]
                order = queue[i]
                if queue[i + 1:]:
                    a.orders[symbol] = queue[i + 1:]
                else:
                    del a.orders[symbol]
            if symbol in a.orders:
                self.log("wait", symbol, "Открытие раньше готовности решения",
                         eligible=a.orders[symbol][0].eligible.isoformat())
            p, q = a.positions.get(symbol), self.s.bars.get(symbol)
            if p and q and q.observed:
                if q.open <= p.stop or (p.target and q.open >= p.target):
                    why = "Открытие через защиту" if q.open <= p.stop else "Цель на открытии"
                    self.sell(symbol, q.open, why, p.source)
                    continue
            if not order:
                continue
            if order.action == "sell" and p:
                self.sell(symbol, q.open if q else None, order.reason, order.source)
            elif order.action == "buy":
                buys.append((order.priority, symbol, order))
            else:
                self.log("skip", symbol, order.reason if order.action == "skip" else "Нет позиции для выхода",
                         source=order.source)
        for _, symbol, order in sorted(buys):
            self.buy(symbol, order)

    def during(self):
        for symbol, p in sorted(self.a.positions.items()):
            q = self.s.bars.get(symbol)
            if symbol in self.exiting or not q or not q.observed:
                continue
            stop, target = q.low <= p.stop, p.target is not None and q.high >= p.target
            if stop and target:
                self.log("ambiguous", symbol, "Порядок касаний неизвестен. Сначала защита",
                         stop=p.stop, target=p.target)
            if stop or target:
                self.sell(symbol, p.stop if stop else p.target, "Защита" if stop else "Цель", p.source,
                          alternative=p.target if stop and target else None)
            elif p.close_below and q.close <= p.close_below:
                self.defer_exit(symbol, "Выход по закрытию", p.source, after_close=True)

    def decisions(self):
        for symbol, signal in sorted(self.s.signals.items()):
            if any(x.forced for x in self.a.orders.get(symbol, [])):
                self.log("skip", symbol, "Обязательный выход уже ожидает исполнения")
                continue
            action, reason = signal.decision()
            closed_day = datetime.fromisoformat(boundary(self.day.isoformat()))
            ready = max(closed_day, signal.ready or closed_day)
            expires = closed_day + timedelta(days=1) if action == "buy" else None
            delay = self.policy.delay_minutes if signal.delay_minutes is None else signal.delay_minutes
            order = Order(action=action, reason=reason, source=f"{self.day}/{symbol}", ready=ready,
                          eligible=ready + timedelta(minutes=delay), expires=expires, priority=signal.priority,
                          stop=signal.stop, target=signal.target, close_below=signal.close_below)
            self.a.orders.setdefault(symbol, []).append(order)
            self.log("decision", symbol, reason, source=order.source, votes=signal.votes, ready=ready.isoformat(),
                     eligible=order.eligible.isoformat(), action=action, stop=signal.stop,
                     expires=expires.isoformat() if expires else None)

    def run(self) -> Day:
        self.balances()
        self.expire()
        if self.s.main:
            self.mark()
            self.opening()
            self.during()
            self.mark(close=True)
            self.decisions()
        else:
            for p in self.a.positions.values():
                p.stale = True
            self.log("skip", "—", "Сессия за пределами учебного режима")
        return self.finish()

    def finish(self) -> Day:
        """Проверка баланса и неизменяемая копия результата на закрытие."""
        a = self.a
        summary = totals(a, a.due(), self.policy)
        a.peak = max(a.peak, summary["equity"])
        summary.update(realized=a.realized, income=a.income, fees=a.fees, friction=a.friction,
                       pending=sum(len(batch) for batch in a.orders.values()),
                       risks={k: exposure(p, self.policy) for k, p in a.positions.items()},
                       marks={k: value(p) for k, p in a.positions.items()})
        if a.cash < 0 or summary["equity"] != self.case.capital + a.realized + a.income + summary["unrealized"]:
            raise ArithmeticError("Нарушено равенство баланса")
        return Day(day=self.day, summary=summary, events=self.events, account=a.model_copy(deep=True))


def simulate(case: Scenario, *, until: int | None = None, previous: Day | None = None) -> list[Day]:
    """Продолжение с закрытия. Предыдущая контрольная точка остаётся неизменной."""
    start = 0
    if previous:
        start = [s.opens.date() for s in case.sessions].index(previous.day) + 1
        account = previous.account.model_copy(deep=True)
    else:
        account = Account(cash=case.capital, peak=case.capital)
    if until is not None and not start <= until <= len(case.sessions):
        raise ValueError("Неверная граница расчёта")
    return [SessionEngine(case, account, s).run() for s in case.sessions[start:until]]
