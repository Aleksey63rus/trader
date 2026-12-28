"""Дневные состояния М3 и исполнение М4 с минутной проверкой защиты."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal as D

from backtesting.pilot_input import TICK
from backtesting.portfolio import Account, Order, Scenario, Session, SessionEngine
from risk.sizing import ZERO, capacity, charge, grid, money, price_for
from trend_models.rules import timeline


def transitions(raw, rule, window):
    """Независимый расчёт переходов. Для штатных окон сверяется с М3."""
    prices = [D(str(r["close"])) for r in raw]
    highs = [D(str(r["high"])) for r in raw]
    lows = [D(str(r["low"])) for r in raw]
    active = False
    result = {}
    for i, row in enumerate(raw):
        old = active
        if rule == "momentum":
            if i < window:
                continue
            active = prices[i] > prices[i-window]
        elif rule == "average":
            if i < 199:
                continue
            active = sum(prices[i+1-window:i+1]) * 200 > sum(prices[i-199:i+1]) * window
        elif rule == "channel":
            upper, lower = window
            if i < upper:
                continue
            if prices[i] > max(highs[i-upper:i]):
                active = True
            elif prices[i] < min(lows[i-lower:i]):
                active = False
        else:
            raise ValueError("Нет такого правила")
        result[row["date"]] = ("hold" if old else "enter") if active else ("exit" if old else "flat")
    return result


def signals(study, windows):
    result = {}
    for symbol, raw in study.daily.items():
        if any(r.get("gap_before") or not r["valid"] for r in raw):
            raise ValueError("Непрерывность окна М3 нарушена")
        reference = timeline(raw)
        for rule, params in windows.items():
            normal = {r["day"]:r["models"][rule]["state"] for r in reference}
            for profile, window in zip(("short","base","long"), params, strict=True):
                states = transitions(raw, rule, window)
                if profile == "base" and any(states.get(day, "unknown") != state for day,state in normal.items()):
                    raise ValueError(f"Расхождение с М3 {rule} {symbol}")
                result[symbol,rule,profile] = normal if profile == "base" else states
    return result


def sessions(study, symbols, moment):
    following = dict(zip(study.main, study.main[1:]))
    result = []
    for day in study.days:
        active = day in study.main
        bars = {s:study.tapes[s][day].quote(s,moment) for s in symbols} if active else {}
        result.append(Session(opens=f"{day}T{moment}", closes=f"{day}T18:40",
                              settles=date.fromisoformat(following[day]) if day in following else date.max,
                              main=active, bars=bars))
    return result


def stop_touch(minutes, stop, start="10:00", end="18:40"):
    for m in minutes:
        if start <= m.tag < end and m.low <= stop:
            return m.tag, min(stop,m.open)
    return None


class PilotDay(SessionEngine):
    """Активная модель. Тариф, доступный объём, лоты и расчёты общие с М4."""
    entry_hours = 24

    def log(self, kind, symbol, reason, **details):
        super().log(kind, symbol, reason, time=self.moment, **details)

    def protective(self, tapes, start, end):
        touches = []
        for symbol,p in sorted(self.a.positions.items()):
            if symbol in self.exiting:
                continue
            hit = stop_touch(tapes[symbol].prices,p.stop,start,end)
            if hit:
                touches.append((hit[0],symbol,hit[1]))
        for tag,symbol,price in sorted(touches):
            self.moment = tag
            p = self.a.positions[symbol]
            self.sell(symbol,price,"Разрыв через защиту" if price < p.stop else "Защита",p.source)

    def issue(self, symbol, state, close, rule, wait):
        if state not in ("enter","exit"):
            return
        entering = state == "enter"
        if any(o.action == "sell" for o in self.a.orders.get(symbol, [])):
            self.log("skip",symbol,"Есть незавершённый выход",state=state)
            return
        ready = datetime.combine(self.day + timedelta(days=1), datetime.min.time())
        eligible = ready + timedelta(minutes=self.policy.delay_minutes)
        if wait:
            eligible = max(eligible, wait)
        order = Order(action="buy" if entering else "sell", source=f"{rule}/{self.day}/{symbol}",
                      reason="Вход М3" if entering else "Выход М3", ready=ready, eligible=eligible,
                      expires=ready+timedelta(hours=self.entry_hours) if entering else None, priority=0,
                      stop=grid(close*D("0.96"), TICK) if entering else None)
        self.a.orders[symbol] = [order]
        self.log("decision",symbol,order.reason,source=order.source,stop=order.stop,signal_close=close,
                 eligible=eligible.isoformat(),expires=order.expires.isoformat() if entering else None)

    def process(self, states, prices, tapes, rule, wait):
        self.moment = "00:00"
        self.balances()
        self.expire()
        if self.s.main:
            start = self.s.opens.strftime("%H:%M")
            if start > "10:00":
                self.protective(tapes,"10:00",start)
            self.moment = start
            self.mark()
            self.opening()
            self.protective(tapes,start,"18:40")
        self.moment = "D"
        for symbol,p in self.a.positions.items():
            p.mark, p.marked, p.stale = prices[symbol], self.day.isoformat(), False
        for symbol,state in sorted(states.items()):
            self.issue(symbol,state,prices[symbol],rule,wait)
        return self.finish()


def passive_entry(q, budget, policy):
    """Пассивное удержание. Риск по стопу для него не задан."""
    entry = price_for(q.open, q.tick, policy, buy=True)
    fee = charge(entry,q.lot,policy)
    cost = money(entry*q.lot) + fee
    lots = min(int(budget // cost),capacity(q,policy)//q.lot)
    return dict(quantity=lots*q.lot,price=entry,fee=lots*fee,amount=lots*cost,
                friction=money((entry-q.open)*lots*q.lot))


def passive(case, dates, prices, symbols, mode, lag):
    cash, fees, friction = case.capital,ZERO,ZERO
    holdings, result, openings = {}, [], 0
    for day,session in zip(dates,case.sessions,strict=True):
        events = []
        if mode == "hold" and day != dates[0] and session.main:
            openings += 1
            if openings == 1+int(lag):
                for symbol in sorted(symbols):
                    fill = passive_entry(session.bars[symbol], case.capital/len(symbols),case.policy)
                    if not fill["quantity"]:
                        events.append(dict(kind="blocked",symbol=symbol,reason="Недостаточно объёма или денег"))
                        continue
                    cash -= fill["amount"]
                    fees += fill["fee"]
                    friction += fill["friction"]
                    holdings[symbol] = fill["quantity"]
                    events.append(dict(kind="buy",symbol=symbol,reason="Пассивное удержание",
                                       time=session.opens.strftime("%H:%M"),**fill))
        marked = sum((money(prices[s][day]*qty) for s,qty in holdings.items()), ZERO)
        if cash < 0:
            raise ArithmeticError("Перерасход пассивного счёта")
        result.append(dict(day=day, equity=cash+marked, cash=cash, due=ZERO, fees=fees, friction=friction,
                           realized=ZERO,unrealized=cash+marked-case.capital, shares=holdings.copy(),
                           pending=0,events=events))
    return result


def simulate_trial(study, rules, schedule, trial, policy, capital, symbols, *, entry_hours=24):
    if entry_hours not in (24, 48, 72):
        raise ValueError("Неизвестный срок входа")
    prices = {s:{r["date"]:D(str(r["close"])) for r in study.daily[s]} for s in symbols}
    case = Scenario(capital=capital, policy=policy, sessions=schedule)
    lag = trial.profile=="lag"
    if trial.rule in ("hold","cash"):
        return passive(case,study.days,prices,symbols,trial.rule,lag)
    account = Account(cash=capital, peak=capital)
    profile = trial.profile if trial.profile in ("short","long") else "base"
    result = []
    for i, (day, session) in enumerate(zip(study.days,schedule,strict=True)):
        wait = None
        if lag:
            wait = next((x.opens for x in schedule[i+1:] if x.main),datetime.max)
        states = {s:rules[s,trial.rule,profile][day] for s in symbols}
        tape = {s:study.tapes[s][day] for s in symbols} if session.main else {}
        marks = {s:prices[s][day] for s in symbols}
        engine = PilotDay(case,account,session)
        engine.entry_hours = entry_hours
        closed = engine.process(states,marks,tape,trial.rule,wait)
        summary = closed.summary
        events = []
        for e in closed.events:
            detail = {k:v for k,v in e.items() if k not in ("plan","shares")}
            if e.get("plan"):
                detail.update(limit=e["plan"]["reason"],risk=e["plan"]["risk"],stop=e["plan"].get("stop"))
            if detail.get("settles") == date.max.isoformat():
                detail["settles"] = None
            events.append(detail)
        result.append(dict(day=day, equity=summary["equity"], cash=account.cash,due=account.due(),
                           fees=account.fees,friction=account.friction,realized=account.realized,
                           unrealized=summary["unrealized"],shares={s:p.shares for s,p in account.positions.items()},
                           pending=summary["pending"],events=events))
    return result
