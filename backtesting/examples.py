"""Синтетические сессии. Никаких подключений к рыночным данным или счёту."""
from datetime import datetime, timedelta

from backtesting.portfolio import Bar, Scenario, Session, Signal
from risk.sizing import Policy
from trend_models.rules import MODELS

A, B, C = "DEMO-A", "DEMO-B", "DEMO-C"
MANUAL = Policy(commission_pct=0, fixed_per_lot="2.50", half_spread=0, slippage=0)
CASH_ONLY = Policy(**(MANUAL.model_dump() | dict(trade_pct=100, budget=1000, portfolio_pct=100,
                                                 issuer_pct=100, sector_pct=100, group_pct=100)))
TITLES = {
    "cash": ("Две покупки", "У каждой бумаги доступно 8 лотов. Проверьте, как делится общий остаток."),
    "actions": ("Выплата и гэп", "От права на дивиденд до расчёта продажи после дробления и остановки."),
    "both": ("Два касания", "Защита и цель внутри одной свечи. В баланс попадает нижняя граница."),
    "delay": ("Задержка решения", "Первый вход пропущен и истёк. После сброса проверяем новую идею и выход по закрытию."),
    "priority": ("Выход и расчёты", "Конфликт моделей и продажа перед покупкой. Выручка доступна позже."),
    "halt": ("Частичный выход", "Закрытый рынок, ценовой коридор, ограниченный объём и остаток позиции."),
    "limits": ("Лимиты портфеля", "Стандартный тариф, связанные позиции, издержки, открытый результат и разногласие."),
}


def bar(name=A, price=100, *, available=10000, **changes):
    data = dict(issuer=name, sector="INDUSTRY", group="RELATED", lot=10, tick="0.01",
                open=price, low=price, high=price, close=price, available=available, floor=1, ceiling=200)
    return Bar(**(data | changes))


def vote(*states, **options):
    votes = dict(zip(MODELS, states or ("enter",) * 3, strict=True))
    return Signal(votes=votes, **({"stop": 96} | options))


def session(number, bars=None, **kwargs):
    start = datetime(2026, 2, 2, 10) + timedelta(days=number - 1)
    return Session(opens=start, closes=start + timedelta(hours=8), settles=(start + timedelta(days=1)).date(),
                   bars=bars if bars is not None else {A: bar()}, **kwargs)


def examples():
    both = {A: bar(), B: bar(B)}
    first = session(1, signals={A: vote()})
    buy = session(2, {A: bar(available=1000)})
    exit_signal = vote("enter", "exit", "hold")
    return {
        "cash": Scenario(capital=12030, policy=CASH_ONLY, sessions=[
            session(1, both, signals={B: vote(), A: vote()}),
            session(2, {B: bar(B, available=800), A: bar(available=800)}),
            session(3, {A: bar(price=102), B: bar(B, 99)}),
        ]),
        "actions": Scenario(policy=MANUAL, sessions=[
            first, session(2, {A: bar(available=1200)}),
            session(3, {A: bar(price=98)}, dividends={"DIV": dict(symbol=A, per_share=2)}),
            session(4, {A: bar(price=49)}, splits={A: 2}),
            session(5, {A: bar(price=49, trading=False)}, credits=["DIV"]),
            session(6, {A: bar(price=44)}), session(7, {}),
        ]),
        "both": Scenario(policy=MANUAL, sessions=[
            session(1, signals={A: vote(target=108)}), buy,
            session(3, {A: bar(low=95, high=109)}), session(4, {}),
        ]),
        "delay": Scenario(policy=MANUAL, sessions=[
            session(1, signals={A: vote(ready="2026-02-03T09:50", close_below=99)}),
            session(2, {A: bar(price=103)}, signals={A: vote("flat", "flat", "flat")}),
            session(3, signals={A: vote(close_below=99)}),
            session(4, {A: bar(available=1000, close=98, low=97)}),
            session(5, {A: bar(price=97)}), session(6, {}),
        ]),
        "priority": Scenario(capital=10025, policy=CASH_ONLY, sessions=[
            first, session(2, both, signals={A: exit_signal, B: vote()}),
            session(3, {A: bar(price=102), B: bar(B)}, signals={B: vote()}),
            session(4, both),
        ]),
        "halt": Scenario(policy=MANUAL, sessions=[
            first, session(2, {A: bar(available=1000)}, signals={A: exit_signal}),
            session(3, {A: bar(trading=False)}), session(4, {A: bar(price=101, ceiling=100)}),
            session(5, {A: bar(price=101, available=400)}), session(6, {A: bar(price=99)}), session(7, {}),
        ]),
        "limits": Scenario(sessions=[
            session(1, both | {C: bar(C)}, signals={A: vote(), B: vote(), C: vote("enter", "flat", "hold")}),
            session(2, both), session(3, {A: bar(price=105), B: bar(B, 98)}),
        ]),
    }
