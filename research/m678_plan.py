"""Предварительная регистрация экспериментов М6–М8 отдельно от рабочих потоков."""
from dataclasses import dataclass
from typing import Literal

from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.m5_seven_protocol import NAMES, PERIODS, CAPITAL, StudyExperiment, StudyPlan
from research.m678_data import HOME, read
from scenario_journal import ledger
from scenario_journal.contracts import Command

DOC = ROOT/"docs/M678_PROTOCOL.md"
BOOK = ROOT/"data/journals/m678/lab.sqlite"
VERSION = "lab-1"
RANGES = {**PERIODS,"shift":("2026-09-14",PERIODS["B"][1])}
MODELS = {
    "hold": (), "cash": (), "average": ("average",), "channel": ("channel",),
    "momentum": ("momentum",), "mean": ("mean",), "strength": ("strength",),
    "with_mean": ("average","mean"), "with_strength": ("average","strength"),
    "mix": ("average","mean","strength"),
}
VARIANTS = ("volatility","correlation","regime","half")
EXTRA = ("cost","strict","open")
STATS = ("net_pct","drawdown_pct","final","fees","friction","income","buys","daily_proof","beyond","impossible")


class Lab(StudyExperiment):
    code: Literal["lab-1"]


class Plan(StudyPlan):
    body: Lab


@dataclass(frozen=True)
class Trial:
    period: str
    model: str
    mode: str = "base"

    @property
    def key(self):
        return "/".join((self.period,self.model,self.mode))

    @property
    def reference(self):
        if self.mode != "base":
            return Trial(self.period,self.model).key
        return Trial(self.period,"average" if self.model in ("mix","with_mean","with_strength") else "hold").key


def grid(period):
    for name in MODELS:
        yield Trial(period,name)
    for change in VARIANTS:
        yield Trial(period,"mix",change)
    if period in ("A","B","shift"):
        for change in EXTRA:
            for name in ("hold","average","mean","strength","mix"):
                yield Trial(period,name,change)


def register(fingerprint, home=HOME, book=BOOK):
    spec = dict(protocol=digest(DOC.read_text(encoding="utf8")),source=fingerprint,version=VERSION,
                ranges=RANGES,models=MODELS,cells=[t.key for p in RANGES for t in grid(p)],
                capital=CAPITAL,symbols=NAMES,metrics=STATS)
    proof = digest(spec)
    home.mkdir(parents=True,exist_ok=True)
    save(home/(proof+".json"),encode(spec))
    streams = {}
    for p,(a,b) in RANGES.items():
        body = dict(kind="experiment",code=VERSION,symbols=list(NAMES),universe_on="2026-12-28",
                    idea="Исследование источников идей, портфеля и контекста. Период "+p,
                    parameters=dict(registration=proof,source=fingerprint,period=p,holdout=False,
                                    count=len(list(grid(p)))),cost_model="Условия М4 и М5, проверка расписания Мосбиржи",
                    periods=[dict(name=p,start=a,end=b)],metrics=list(STATS))
        streams[p] = ledger.submit(book,Plan(job="m678-"+proof+"-"+p,body=body))["stream"]
    return proof, streams


def record(stream, trial, metrics, error=None, book=BOOK):
    h = ledger.history(book,stream)
    previous = h["summary"]["head"]
    values = {k:metrics[k] for k in STATS} if error is None else {}
    for event in h["events"][1:]:
        row = event["body"]
        if row["parameters"]["cell"]==trial.key and row["status"]=="finished":
            if error is not None or row["metrics"]!=values:
                raise ValueError("Изменение сохранённого расчёта "+trial.key)
            return
    data = dict(kind="attempt",code=VERSION,parameters=dict(cell=trial.key),
                status="failed" if error else "finished",metrics=values,
                note=error or "Реконструкция на изученных датах, допуск закрыт")
    ledger.submit(book,Command(job="m678-"+digest([previous,data]),previous=previous,body=data))


if __name__=="__main__":
    key, streams = register(read()[-1])
    print(key,ledger.audit(BOOK),sum(len(list(grid(p))) for p in RANGES))
