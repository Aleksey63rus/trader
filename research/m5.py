"""Учебный пилот М5. Протокол и хронология попыток хранятся отдельно от рабочего М2."""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal as D
from uuid import uuid4

from backtesting.pilot import sessions, signals, simulate_trial
from backtesting.pilot_input import OUTPUT, FIRST, LAST, prepare
from backtesting.pilot_metrics import metrics, paired, plain, rounding
from market_data.snapshots import checksum, digest, encode
from research.m1 import save, table
from research.m5_protocol import (BOOK, CAPITAL, POLICIES, UNIVERSES, WINDOWS,
                                  record, register, trials)
from scenario_journal import ledger


def audit(curve, study, trial):
    """Отдельный баланс из исполнений. Не используем стоимость из симулятора как вход."""
    if [r["day"] for r in curve] != study.days:
        raise ValueError("Пропущена дата оценки")
    cash, due, fees = D(CAPITAL),D(0),D(0)
    positions = {}
    prices = {s:{r["date"]:D(str(r["close"])) for r in study.daily[s]} for s in UNIVERSES[trial.universe]}
    for row in curve:
        day = row["day"]
        if day in study.main:
            cash += due
            due = D(0)
        used = {}
        for e in row["events"]:
            if e["kind"] not in ("buy","sell"):
                continue
            symbol,qty = e["symbol"],e["quantity"]
            limit = study.tapes[symbol][day].available // 10
            used[symbol] = used.get(symbol,0)+qty
            if used[symbol] > limit:
                raise ArithmeticError("Объём израсходован повторно")
            fees += e["fee"]
            sign = 1 if e["kind"]=="buy" else -1
            positions[symbol] = positions.get(symbol,0) + sign*qty
            if positions[symbol]<0:
                raise ArithmeticError("Отрицательная позиция")
            if not positions[symbol]:
                del positions[symbol]
            if sign>0:
                cash -= qty*e["price"]+e["fee"]
            else:
                due += qty*e["price"]-e["fee"]
        equity = cash+due+sum(prices[s][day]*q for s,q in positions.items())
        if (cash,due,fees,positions,equity)!=(row["cash"],row["due"],row["fees"],row["shares"],row["equity"]):
            raise ArithmeticError(f"Не совпал баланс {trial.key} {day}")
        if equity!=CAPITAL+row["realized"]+row["unrealized"]:
            raise ArithmeticError("Не сходится результат счёта")


def run(output=OUTPUT, book=BOOK):
    registered = register(output,book)
    study = prepare(output=output)
    if study.evidence["calendar"] != registered["spec"]["calendar"]:
        raise ValueError("Сменился календарь")
    models = signals(study, WINDOWS)
    schedules = {}
    results = {}
    for trial in trials():
        symbols = UNIVERSES[trial.universe]
        minute = "10:15" if trial.profile == "late" else "10:00"
        try:
            if (symbols,minute) not in schedules:
                schedules[symbols,minute] = sessions(study,symbols,minute)
            curve = simulate_trial(study,models,schedules[symbols,minute],trial,
                                   POLICIES[trial.profile],CAPITAL,symbols)
            audit(curve,study,trial)
            score = metrics(curve,CAPITAL)
            record(book,registered["stream"],trial,metrics=score)
        except Exception as exc:
            record(book,registered["stream"],trial,reason=f"{type(exc).__name__}: {exc}"[:1800])
            raise
        results[trial.key] = dict(**asdict(trial),key=trial.key, metrics=score,curve=curve)
    stream = ledger.history(book,registered["stream"])
    attempts = [x["body"] for x in stream["events"] if x["kind"]=="attempt"]
    tests = sum(x["parameters"]["rule"] not in ("cash","hold") for x in attempts)
    for trial in trials():
        if trial.rule in ("cash","hold"):
            continue
        entry = results[trial.key]
        bench = results[trial.benchmark]
        delta = entry["metrics"]["net_pct"]-bench["metrics"]["net_pct"]
        entry.update(benchmark=trial.benchmark,delta=rounding(delta),
                     uncertainty=paired(entry["curve"],bench["curve"],tests))
    return plain(dict(version=registered["spec"]["code"],protocol=registered["proof"],
                      studied=True,admission=False,first=FIRST,last=LAST,initial=CAPITAL,days=len(study.days),
                      main=len(study.main),evidence=study.evidence,results=results,
                      attempts=len(attempts),tests=tests,verified=len(study.days)*len(results)))


def statements(report):
    daily,actions,summary = [],[],[]
    for key,item in report["results"].items():
        summary.append(dict(trial=key,**item["metrics"],delta=item.get("delta"),
                            lower=item.get("uncertainty",{}).get("lower")))
        for row in item["curve"]:
            daily.append(dict(trial=key,**{k:v if k=="shares" or k=="day" else D(v)
                                          for k,v in row.items() if k!="events"}))
            for move in row["events"]:
                actions.append(dict(trial=key,day=row["day"],time=move.get("time"),symbol=move["symbol"],
                                    event=move["kind"],reason=move["reason"],source=move.get("source"),
                                    price=move.get("price"),quantity=move.get("quantity"),fee=move.get("fee"),
                                    stop=move.get("stop"),risk=move.get("risk"),
                                    pnl=D(move["pnl"]) if move.get("pnl") else None,
                                    settles=move.get("settles")))
    return {"summary": summary, "daily": daily, "events": actions}


def exports(dest,report):
    save(dest / "report.json",encode(report))
    for name,rows in statements(report).items():
        table(dest / (name+".csv"),rows)


def calculate():
    from web.routers.pilot import render

    report = run()
    folder = OUTPUT / digest(report)
    folder.mkdir(parents=True,exist_ok=True)
    exports(folder,report)
    journal = ledger.audit(BOOK)
    html = render(report,offline=True)
    edition = folder / digest(html)
    edition.mkdir(exist_ok=True)
    save(edition / "index.html",html.encode("utf8"))
    files = ("report.json","daily.csv","events.csv","summary.csv")
    save(edition / "checksums.json",encode({**{k:checksum(folder/k) for k in files},
                                           "index.html":checksum(edition/"index.html")}))
    temp = OUTPUT / (uuid4().hex+".tmp")
    temp.write_text(folder.name,encoding="ascii")
    temp.replace(OUTPUT/"published")
    print(edition/"index.html",report["attempts"],report["verified"],journal)
    return report


if __name__ == "__main__":
    calculate()
