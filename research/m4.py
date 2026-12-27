"""Сверка семи учебных историй М4 и сборка автономной ведомости."""
from decimal import Decimal as D
import json
from pathlib import Path

from backtesting.examples import A, B, examples
from backtesting.portfolio import simulate
from backtesting.replay import pack, resume, save_point
from market_data.snapshots import ROOT, checksum, digest, encode
from research.m1 import save, table
from web.routers.portfolio import render, samples

OUTPUT = ROOT / "data" / "research" / "m4_20261228"
# Сессия, действие, актив, изменение свободных денег, изменение требований, изменение акций.
# Ручной тариф за 10 шт. даёт 1 002,50 на покупку, 957,50 при выходе по 96.
# Стандартный вход по 100,02 с комиссией 0,51 за лот даёт 1 000,71.
MOVES = {
    "cash": [(2, "buy", A, -8020, 0, 80), (2, "buy", B, -4010, 0, 40)],
    "actions": [(2, "buy", A, -12030, 0, 120), (3, "right", A, 0, 240, 0),
                (4, "split", A, 0, 0, 120), (5, "credit", "DIV", 240, -240, 0),
                (6, "sell", A, 0, 10500, -240), (7, "settle", A, 10500, -10500, 0)],
    "both": [(2, "buy", A, -10025, 0, 100), (3, "sell", A, 0, 9575, -100),
             (4, "settle", A, 9575, -9575, 0)],
    "delay": [(4, "buy", A, -10025, 0, 100), (5, "sell", A, 0, 9675, -100),
              (6, "settle", A, 9675, -9675, 0)],
    "priority": [(2, "buy", A, -10025, 0, 100), (3, "sell", A, 0, 10175, -100),
                 (4, "settle", A, 10175, -10175, 0), (4, "buy", B, -10025, 0, 100)],
    "halt": [(2, "buy", A, -10025, 0, 100), (5, "sell", A, 0, 4030, -40),
             (6, "settle", A, 4030, -4030, 0), (6, "sell", A, 0, 5925, -60),
             (7, "settle", A, 5925, -5925, 0)],
    "limits": [(2, "buy", A, D("-19013.49"), 0, 190), (2, "buy", B, D("-10007.10"), 0, 100)],
}
EQUITY = {
    "cash": [12030, 12000, 12120],
    "actions": [100000, 99970, 99970, 99970, 99970, 98710, 98710],
    "both": [100000, 99975, 99550, 99550],
    "delay": [100000, 100000, 100000, 99775, 99650, 99650],
    "priority": [10025, 10000, 10175, 10150],
    "halt": [100000, 99975, 99975, 99975, 100065, 99930, 99930],
    "limits": [100000, D("99979.41"), D("100729.41")],
}


def audit(name, days):
    moves = MOVES[name].copy()
    cash, due, shares = EQUITY[name][0], 0, {}
    rows = []
    for i, (day, expected) in enumerate(zip(days, EQUITY[name], strict=True), 1):
        for event in day.events:
            kind, symbol = event["kind"], event["symbol"]
            if kind in {"buy", "sell", "credit", "settle", "right", "split"}:
                if not moves or moves[0][:3] != (i, kind, symbol):
                    raise ValueError(f"Неожиданная операция {name} {i} {kind}")
                _, _, _, dc, dr, dq = moves.pop(0)
                cash += dc
                due += dr
                if dq:
                    shares[symbol] = shares.get(symbol, 0) + dq
                    if not shares[symbol]:
                        del shares[symbol]
                rows.append(dict(case=name, day=day.day, kind=kind, symbol=symbol, cash=cash,
                                 due=due, shares=shares.copy(), actual_cash=event["cash"],
                                 actual_due=event["due"], actual_shares=event["shares"]))
            if (cash, due, shares) != (event["cash"], event["due"], event["shares"]):
                raise ValueError(f"Расхождение после операции {name} {i} {kind}")
        a = day.account
        if (cash, due, shares, expected) != (a.cash, a.due(), {k:p.shares for k,p in a.positions.items()},
                                              day.summary["equity"]):
            raise ValueError(f"Расхождение на закрытии {name} {i}")
    if moves:
        raise ValueError(f"Пропуск операции {name}")
    return rows


def build(output: Path = OUTPUT):
    bundle = samples()
    daily, events, checkpoints, moves = [], [], [], []
    for name, case in examples().items():
        days = simulate(case)
        moves.extend(audit(name, days))
        proof = bundle["cases"][name]["proof"]
        reverse = case.model_copy(deep=True)
        for s in reverse.sessions:
            for attr in ("bars", "signals", "splits", "dividends"):
                setattr(s, attr, dict(reversed(list(getattr(s, attr).items()))))
        if digest(pack(reverse, simulate(reverse))) != proof:
            raise ValueError(f"Результат зависит от порядка {name}")
        for i, day in enumerate(days, 1):
            daily.append(dict(case=name, day=day.day, **day.summary))
            for e in day.events:
                events.append(dict(case=name, day=day.day, kind=e["kind"], symbol=e["symbol"], reason=e["reason"],
                                   cash=e["cash"], due=e["due"], shares=e["shares"],
                                   quantity=e.get("quantity"), price=e.get("price"), fee=e.get("fee"),
                                   pnl=e.get("pnl"), upper=e.get("upper"), plan=e.get("plan")))
            if i < len(days):
                key = save_point(output / "points", case, simulate(case, until=i))
                if resume(output / "points", key)["proof"] != proof:
                    raise ValueError(f"Не совпал перезапуск {name} {i}")
                checkpoints.append(dict(case=name, day=day.day, checkpoint=key, proof=proof))
    bundle["audit"] = dict(days=len(daily), operations=len(moves), events=len(events),
                           restored=len(checkpoints), reversed=len(MOVES))
    html = render(bundle, offline=True).encode("utf8")
    destination = output / digest([bundle, digest(html.decode("utf8"))])
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "index.html", html)
    save(destination / "report.json", encode(bundle))
    for name, rows in (("daily", daily), ("events", events), ("balances", moves), ("restart", checkpoints)):
        # Вложенные суммы сохраняем точными строками. В денежных столбцах остаются числа.
        flattened = [{k: json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
                      if isinstance(v, dict) else v for k, v in row.items()} for row in rows]
        table(destination / (name + ".csv"), flattened)
    names = ("index.html", "report.json", "daily.csv", "events.csv", "balances.csv", "restart.csv")
    save(destination / "checksums.json", encode({name: checksum(destination / name) for name in names}))
    print(bundle["audit"], destination)
    return destination


if __name__ == "__main__":
    build()
