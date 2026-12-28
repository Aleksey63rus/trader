"""Предварительная регистрация, режимы испытаний и журнал попыток М2."""
from dataclasses import asdict, dataclass
from pathlib import Path

from backtesting.pilot_input import FIRST, LAST, OUTPUT, SNAPSHOT, VERSION, capture_calendar
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from risk.sizing import Policy
from scenario_journal import ledger
from scenario_journal.contracts import Command
from trend_models.rules import MODELS, STOCKS

DOCUMENT = ROOT / "docs" / "M5_PILOT_PROTOCOL.md"
BOOK = ROOT / "data" / "journals" / "m5" / "pilot.sqlite"
BASKET = "SBER+GAZP"
UNIVERSES = {BASKET: STOCKS, **{s:(s,) for s in STOCKS}}
PROFILES = {"base":"Базовые условия", "cost":"Двойные расходы", "late":"Открытие 10:15",
            "lag":"Перенос на сессию", "short":"Меньшие окна", "long":"Большие окна"}
POLICIES = {name: Policy(commission_pct="0.1", half_spread=2, slippage=2) if name == "cost" else Policy()
            for name in PROFILES}
CAPITAL = 100000
WINDOWS = {"momentum":(113,126,139), "average":(45,50,55), "channel":((18,9),(20,10),(22,11))}
METRICS = ["final", "net_pct", "drawdown_pct", "fees", "friction", "turnover_pct",
           "exposure_pct", "closed", "missed", "open", "daily_proof"]


@dataclass(frozen=True)
class Trial:
    universe: str
    rule: str
    profile: str

    @property
    def key(self):
        return f"{self.universe}/{self.rule}/{self.profile}"

    @property
    def benchmark(self):
        return Trial(self.universe, "hold", self.profile if self.profile in ("lag","late","cost") else "base").key


def trials():
    for group in UNIVERSES:
        yield Trial(group, "cash", "base")
        for profile in ("base", "cost", "late", "lag"):
            yield Trial(group, "hold", profile)
        for rule in MODELS:
            for profile in PROFILES:
                yield Trial(group, rule, profile)


def specification(calendar):
    return dict(code=VERSION, snapshot=SNAPSHOT, calendar=calendar["proof"], period=[FIRST,LAST],
                document=digest(DOCUMENT.read_text(encoding="utf8")), minute="10:00",
                stop_factor="0.96", cash=CAPITAL, policy=Policy().model_dump(mode="json"),
                costs=POLICIES["cost"].model_dump(mode="json"), windows=WINDOWS,
                attempts=[x.key for x in trials()], metrics=METRICS)


def register(output=OUTPUT, book=BOOK):
    spec = specification(capture_calendar(output))
    proof = digest(spec)
    path = output / "registry"
    path.mkdir(parents=True, exist_ok=True)
    save(path / (proof+".json"), encode(spec))
    body = dict(kind="experiment", code=VERSION, symbols=list(STOCKS), universe_on="2026-12-27",
                idea="М5. Учебная сверка трёх правил на изученных датах SBER и GAZP",
                parameters=dict(proof=proof, snapshot=SNAPSHOT, calendar=spec["calendar"], cash=CAPITAL,
                                check="10:00 МСК", stop="96% закрытия сигнала, вниз до шага",
                                attempts=len(spec["attempts"]), policy=digest(spec["policy"]),
                                protocol=spec["document"], benchmark="50/50, деньги 0%, без реинвестирования",
                                threshold="2 п. п. в год и просадка не больше пассивной", holdout=False),
                cost_model="М4, 0,05% и 2 шага на сторону. Варианты по протоколу",
                periods=[dict(name="Изученный период",start=FIRST,end=LAST)],metrics=METRICS)
    event = ledger.submit(book,Command(job="plan-"+proof,body=body))
    return dict(proof=proof, stream=event["stream"], spec=spec)


def record(book: Path, stream, trial, *, metrics=None, reason=None, version=VERSION):
    history = ledger.history(book,stream)
    params = asdict(trial)
    finished = [x for x in history["events"] if x["kind"] == "attempt"
                and x["body"]["parameters"] == params and x["body"]["status"] == "finished"]
    values = {key: metrics[key] for key in METRICS} if metrics else {}
    if finished and not reason:
        if finished[-1]["body"]["metrics"] != values:
            raise ValueError("Повтор дал другой результат. Нужна новая регистрация")
        return
    previous = history["summary"]["head"]
    body = dict(kind="attempt", code=version, parameters=params, metrics=values,
                status="failed" if reason else "finished",
                note=reason or "Техническая проверка на изученных датах без допуска к торговле")
    job = "trial-" + digest([stream,previous,body])
    ledger.submit(book, Command(job=job,previous=previous,body=body))


if __name__ == "__main__":
    plan = register()
    print(plan["proof"], len(plan["spec"]["attempts"]), ledger.audit(BOOK))
