"""Изолированное сравнение сроков. М3 и рабочие поля ордеров не изменяются."""
from dataclasses import asdict
from decimal import Decimal

from backtesting.pilot import sessions, signals, simulate_trial
from backtesting.pilot_input import FIRST, LAST, OUTPUT, SNAPSHOT, capture_calendar, prepare
from backtesting.pilot_metrics import metrics, paired, plain, rounding
from market_data.m5_iss import HOME, SYMBOLS, THROUGH
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.m5 import audit
from research.m5_protocol import (CAPITAL, METRICS, POLICIES, UNIVERSES, WINDOWS, Trial, record)
from scenario_journal import ledger
from scenario_journal.contracts import Command
from web.routers.pilot import load_report

PILOT = "55575b5122021b6e4aea3f45724adba8a0542398b1c9459776ba174fa62764c9"
DOCUMENT = ROOT / "docs" / "M5_EXTENSION_PROTOCOL.md"
BOOK = ROOT / "data" / "journals" / "m5" / "extension.sqlite"
VERSION = "expiry-1"
HOURS = (24, 48, 72)
COSTS = ("base", "cost")


def grid():
    for universe in UNIVERSES:
        for profile in COSTS:
            for rule in WINDOWS:
                for hours in HOURS:
                    yield Trial(universe, rule, f"{profile}-{hours}h"), Trial(universe, rule, profile), hours


def register(home=HOME, book=BOOK):
    spec = dict(version=VERSION, calendar=capture_calendar(OUTPUT)["proof"], snapshot=SNAPSHOT,
                protocol=digest(DOCUMENT.read_text(encoding="utf8")), pilot=PILOT,
                range=[FIRST, LAST], capital=CAPITAL, minute="10:00", factor="0.96",
                policies={p: POLICIES[p].model_dump(mode="json") for p in COSTS},
                checks=[t.key for t, _, _ in grid()], windows=WINDOWS, metrics=METRICS,
                screen=SYMBOLS, development_end=THROUGH, forward=[126, 126, 252])
    proof = digest(spec)
    folder = home / "registry"
    folder.mkdir(exist_ok=True, parents=True)
    save(folder / (proof + ".json"), encode(spec))
    body = dict(kind="experiment", code=VERSION, symbols=["SBER", "GAZP"], universe_on="2026-12-28",
                idea="М5. Срок входа после дневного сигнала. Изученный участок принятого пилота",
                parameters=dict(proof=proof, pilot=PILOT, protocol=spec["protocol"], hours="24/48/72",
                                tests=len(spec["checks"]), threshold="2 п. п. в год, просадка не выше",
                                holdout=False),
                cost_model="Учебная М4, базовые и удвоенные расходы",
                periods=[dict(name="Изученный период", start=FIRST, end=LAST)], metrics=METRICS)
    event = ledger.submit(book, Command(job="plan-" + proof, body=body))
    return dict(proof=proof, stream=event["stream"], spec=spec)


def compare(home=HOME, book=BOOK):
    registration = register(home, book)
    pilot = load_report(OUTPUT)
    if digest(pilot) != PILOT:
        raise ValueError("Требуется принятый пользователем пилот")
    study = prepare(output=OUTPUT)
    if study.evidence["calendar"] != registration["spec"]["calendar"]:
        raise ValueError("Сменился календарь")
    models = signals(study, WINDOWS)
    schedules = {u: sessions(study, names, "10:00") for u, names in UNIVERSES.items()}
    results = {}
    stream = registration["stream"]
    for test, trial, hours in grid():
        try:
            curve = simulate_trial(study, models, schedules[test.universe], trial, POLICIES[trial.profile],
                                   CAPITAL, UNIVERSES[test.universe], entry_hours=hours)
            audit(curve, study, trial)
            score = metrics(curve, CAPITAL)
            if hours == 24:
                old = pilot["results"][trial.key]
                if plain(curve) != old["curve"] or score != old["metrics"]:
                    raise ValueError(f"Контроль не повторил пилот {trial.key}")
            record(book, stream, test, metrics=score, version=VERSION)
        except Exception as exc:
            record(book, stream, test, reason=f"{type(exc).__name__}: {exc}"[:1800], version=VERSION)
            raise
        results[test.key] = dict(**asdict(trial), hours=hours, metrics=score, curve=curve)
    events = ledger.history(book, stream)["events"]
    tests = pilot["tests"] + len(events) - 1 + sum(h != 24 for _, _, h in grid())
    for test, trial, hours in grid():
        row = results[test.key]
        control = results[trial.key + "-24h"]
        hold = pilot["results"][trial.benchmark]
        passive = [dict(day=x["day"], equity=Decimal(x["equity"])) for x in hold["curve"]]
        row.update(hold=hold["metrics"]["net_pct"], hold_dd=hold["metrics"]["drawdown_pct"],
                   cash=pilot["results"][trial.universe + "/cash/base"]["metrics"]["net_pct"],
                   delta=rounding(row["metrics"]["net_pct"] - control["metrics"]["net_pct"]),
                   vs_hold=paired(row["curve"], passive, tests),
                   vs_control=paired(row["curve"], control["curve"], tests) if hours != 24 else None)
    return plain(dict(protocol=registration["proof"], pilot=PILOT, calendar=study.evidence["calendar"],
                      attempts=len(events)-1, tests=tests, saved=events[0]["saved_at"],
                      last_attempt=events[-1]["saved_at"], results=results, ledger=ledger.audit(book),
                      balances=len(study.days)*len(results), controls=sum(h == 24 for _, _, h in grid())))


if __name__ == "__main__":
    plan = register()
    print(plan["proof"], plan["stream"], len(plan["spec"]["checks"]), ledger.audit(BOOK))
