"""Единая арифметика учебного портфеля М4. Все суммы в рублях, объёмы в акциях."""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

D = Decimal
ZERO = D(0)
CENT = D("0.01")
Price = Annotated[D, Field(gt=0, max_digits=16, decimal_places=6)]
Money = Annotated[D, Field(ge=0, max_digits=18, decimal_places=2)]
Percent = Annotated[D, Field(ge=0, le=100, decimal_places=4)]
Code = Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9_-]{0,23}$")]
Count = Annotated[int, Field(strict=True, ge=0, le=10**10)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


class Policy(Model):
    trade_pct: Percent = D(1)
    budget: Money | None = None
    portfolio_pct: Percent = D(3)
    issuer_pct: Percent = D(20)
    sector_pct: Percent = D(40)
    group_pct: Percent = D(30)
    slots: int = Field(default=3, ge=1, le=100, strict=True)
    drawdown_pct: Percent = D(10)
    participation_pct: Percent = D(10)
    commission_pct: Percent = Field(default=D("0.05"), le=5)
    fixed_per_lot: Money = ZERO
    half_spread: int = Field(default=1, ge=0, le=100, strict=True)
    slippage: int = Field(default=1, ge=0, le=100, strict=True)
    gap_pct: Percent = D(10)
    delay_minutes: int = Field(default=15, ge=0, le=10080, strict=True)


class Quote(Model):
    issuer: Code | None = None
    sector: Code | None = None
    group: Code | None = None
    lot: Count | None = None
    tick: Price | None = None
    open: Price | None = None
    floor: Price | None = None
    ceiling: Price | None = None
    available: Count | None = None
    trading: bool = True
    fresh: bool = True


class Protection(Model):
    stop: Price | None = None
    target: Price | None = None
    close_below: Price | None = None


class Position(Protection):
    issuer: Code
    sector: Code
    group: Code
    lot: int = Field(gt=0)
    tick: Price
    shares: int = Field(gt=0)
    cost: Money
    mark: D = Field(gt=0)
    marked: str
    stale: bool = False
    stop: Price
    source: str


class Inventory(Model):
    cash: Money
    peak: Money
    positions: dict[Code, Position] = Field(default_factory=dict, max_length=100)


def money(x: D) -> D:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def grid(price: D, tick: D, *, up=False) -> D:
    mode = ROUND_CEILING if up else ROUND_FLOOR
    return (price / tick).to_integral_value(rounding=mode) * tick


def capacity(q: Quote, policy: Policy) -> int:
    return int((q.available or 0) * policy.participation_pct / 100)


def price_for(price: D, tick: D, policy: Policy, *, buy=False) -> D:
    offset = (policy.half_spread + policy.slippage) * tick
    return grid(price, tick, up=buy) + (offset if buy else -offset)


def charge(price: D, lot: int, policy: Policy) -> D:
    commission = price * lot * policy.commission_pct / 100 + policy.fixed_per_lot
    return commission.quantize(CENT, rounding=ROUND_CEILING)


def proceeds(price: D, lot: int, policy: Policy) -> D:
    return money(price * lot) - charge(price, lot, policy)


def market_problem(q: Quote | None) -> str:
    if q is None:
        return "Нет котировки"
    if not q.trading:
        return "Торги приостановлены"
    if not q.fresh or q.open is None:
        return "Нет свежей цены"
    if not q.lot or not q.tick:
        return "Неизвестен лот или шаг"
    if q.open % q.tick:
        return "Открытие вне шага цены"
    if not q.floor or not q.ceiling or not q.floor <= q.open <= q.ceiling:
        return "Не подтверждён ценовой коридор"
    if q.available is None:
        return "Неизвестен доступный объём"
    return ""


def value(p: Position) -> D:
    return money(p.shares * p.mark)


def exposure(p: Position, policy: Policy) -> D:
    """Выше безубытка учитываем и возможную потерю накопленного роста."""
    # При неполном исполнении ниже защиты остаток уже стоит дешевле уровня выхода.
    exit_price = price_for(min(p.stop, p.mark), p.tick, policy)
    lots = p.shares // p.lot
    recovery = lots * max(ZERO, proceeds(max(ZERO, exit_price), p.lot, policy))
    return max(ZERO, max(p.cost, value(p)) - recovery)


def totals(book: Inventory, due: D, policy: Policy) -> dict:
    holdings = sum((value(p) for p in book.positions.values()), ZERO)
    basis = sum((p.cost for p in book.positions.values()), ZERO)
    risk = sum((exposure(p, policy) for p in book.positions.values()), ZERO)
    equity = book.cash + due + holdings
    peak = max(book.peak, equity)
    drawdown = (peak - equity) * 100 / peak if peak else ZERO
    return dict(equity=equity, cash=book.cash, due=due, holdings=holdings, unrealized=holdings - basis,
                risk=risk, risk_limit=money(equity * policy.portfolio_pct / 100),
                drawdown=money(drawdown), paused=drawdown >= policy.drawdown_pct)


LIMITS = {"budget": "Риск сделки", "cash": "Деньги", "liquidity": "Объём",
          "issuer": "Эмитент", "sector": "Отрасль", "group": "Связанные бумаги",
          "portfolio": "Риск портфеля"}


def lots_within(amount: D, unit: D) -> int:
    return int(max(ZERO, amount) // unit)


def size(book: Inventory, due: D, policy: Policy, symbol: str, q: Quote | None,
         protection: Protection, *, used: int = 0) -> dict:
    """Не меняет счёт. Объём уже исполненных операций не используется повторно."""
    before = totals(book, due, policy)
    equity, risk = before["equity"], before["risk"]
    budget = equity * policy.trade_pct / 100
    if policy.budget is not None:
        budget = min(budget, policy.budget)
    plan = dict(symbol=symbol, lots=0, shares=0, budget=budget.quantize(CENT, rounding=ROUND_FLOOR),
                cost=ZERO, risk=ZERO, before=risk, after=risk, cash_left=book.cash, caps={})

    def reject(reason):
        return dict(plan, reason=reason)

    problem = market_problem(q)
    if problem:
        return reject(problem)
    if not all((q.issuer, q.sector, q.group)):
        return reject("Не определены эмитент, отрасль или связанные бумаги")
    if symbol in book.positions:
        return reject("Позиция уже есть. Повторное увеличение отключено")
    if len(book.positions) >= policy.slots:
        return reject("Лимит числа позиций")
    if any(p.stale for p in book.positions.values()):
        return reject("Есть позиция без свежей оценки")
    if before["paused"]:
        return reject("Лимит просадки")
    stop = protection.stop
    if not stop or stop >= q.open or stop % q.tick:
        return reject("Нужна защита ниже открытия с учётом шага")
    entry = price_for(q.open, q.tick, policy, buy=True)
    exit_price = price_for(stop, q.tick, policy)
    if not q.floor <= entry <= q.ceiling:
        return reject("Покупка за ценовым коридором")
    if exit_price < q.floor:
        return reject("Защитный выход ниже доступной границы цены")
    if protection.target and (protection.target <= entry or protection.target % q.tick):
        return reject("Цель должна быть выше входа и на шаге цены")
    if protection.close_below and (protection.close_below >= q.open or protection.close_below % q.tick):
        return reject("Некорректный уровень выхода по закрытию")
    lot = q.lot
    fee_in = charge(entry, lot, policy)
    cost = money(entry * lot) + fee_in
    if exit_price <= 0 or proceeds(exit_price, lot, policy) <= 0 or money(entry * lot) <= 0:
        return reject("Расходы или округление исключают выход")
    risk_lot = cost - proceeds(exit_price, lot, policy)
    if risk_lot <= 0:
        return reject("Риск лота ниже точности расчёта")
    caps = dict(budget=lots_within(budget, risk_lot), cash=lots_within(book.cash, cost),
                liquidity=max(0, capacity(q, policy) - used) // lot)
    for name in ("issuer", "sector", "group"):
        # Уже уплаченная комиссия уменьшила капитал. Повторно лимит ею не занимаем.
        occupied = sum(value(p) for p in book.positions.values()
                       if getattr(p, name) == getattr(q, name))
        room = equity * getattr(policy, name + "_pct") / 100 - occupied
        caps[name] = lots_within(room, cost)
    caps["portfolio"] = lots_within(equity * policy.portfolio_pct / 100 - risk, risk_lot)
    n = min(caps.values())
    gap_open = grid(stop * (100 - policy.gap_pct) / 100, q.tick)
    gap_price = max(ZERO, price_for(gap_open, q.tick, policy))
    gap_net = max(ZERO, proceeds(gap_price, lot, policy))
    limiting = ", ".join(label for key, label in LIMITS.items() if caps[key] == n)
    plan.update(lots=n, shares=n * lot, caps=caps, reason=limiting, entry=entry, stop=stop,
                exit_price=exit_price, lot_cost=cost, lot_risk=risk_lot, fee_in=fee_in * n,
                fee_out=charge(exit_price, lot, policy) * n, cost=n * cost, risk=n * risk_lot,
                after=risk + n * risk_lot, cash_left=book.cash - n * cost, gap_open=gap_open,
                gap_risk=n * (cost - gap_net), gap_in_band=q.floor <= gap_price <= q.ceiling,
                friction=(entry - q.open + stop - exit_price) * n * lot)
    return plan
