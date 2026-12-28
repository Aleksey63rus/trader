"""Опыт на семи акциях. Изолированная специализация эксперимента М2 без расширения рабочих сигналов."""
from dataclasses import dataclass
from typing import Literal
from pydantic import Field

from market_data.m5_terms import HOME, SYMBOLS, THROUGH, source_data
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.m5_protocol import CAPITAL, WINDOWS, POLICIES
from risk.sizing import Policy
from scenario_journal import ledger
from scenario_journal.contracts import Command, Experiment

VERSION = "seven-1"
DOC = ROOT / "docs/M5_SEVEN_PROTOCOL.md"
BOOK = ROOT / "data/journals/m5/seven.sqlite"
NAMES = tuple(SYMBOLS)
LONG = {"A":("2017-02-01","2021-12-31"), "B":("2023-02-01",THROUGH)}
YEARS = {str(y):(max(f"{y}-01-01",lo), min(f"{y}-12-31",hi))
         for lo,hi in LONG.values() for y in range(int(lo[:4]),int(hi[:4])+1)}
PERIODS = {**LONG, **YEARS}
OPTIONS = ("cost","late","strict","price","short","long")
STRATEGIES = tuple(WINDOWS)
STATS = ["net_pct","drawdown_pct","final","fees","friction","income","open","closed","buys","daily_proof"]
POLICY = {**POLICIES, "strict":Policy(participation_pct="1"),"price":Policy()}


class StudyExperiment(Experiment):
    code: Literal["seven-1"]
    symbols: list[Literal["SBER","GAZP","LKOH","ROSN","NVTK","MGNT","NLMK"]] = Field(min_length=7,max_length=7)


class StudyPlan(Command):
    body: StudyExperiment


@dataclass(frozen=True)
class Run:
    period: str
    group: str
    profile: str
    strategy: str

    @property
    def names(self):
        if self.group=="all":
            return NAMES
        if self.group.startswith("no-"):
            return tuple(s for s in NAMES if s!=self.group[3:])
        return (self.group,)

    @property
    def key(self):
        return "/".join((self.period,self.group,self.profile,self.strategy))

    @property
    def comparison(self):
        return Run(self.period,self.group,"base" if self.profile in ("short","long") else self.profile,"hold").key


def grid(period):
    for group in (("all",*["no-"+s for s in NAMES]) if period in LONG else ("all",*NAMES)):
        if not group.startswith("no-"):
            yield Run(period,group,"base","cash")
        for model in ("hold",*STRATEGIES):
            yield Run(period,group,"base",model)
    if period in LONG:
        for profile in OPTIONS:
            if profile not in ("short","long"):
                yield Run(period,"all",profile,"hold")
            for model in STRATEGIES:
                yield Run(period,"all",profile,model)


def register(source, book=BOOK, home=HOME):
    spec = dict(version=VERSION, source=source, document=digest(DOC.read_text(encoding="utf8")),
                symbols=NAMES, periods=PERIODS, capital=CAPITAL, windows=WINDOWS,
                plans={k:v.model_dump(mode="json") for k,v in POLICY.items()}, stats=STATS,
                cells=[r.key for p in PERIODS for r in grid(p)], cutoff=THROUGH)
    proof = digest(spec)
    path = home / "registry"
    path.mkdir(exist_ok=True,parents=True)
    save(path / (proof + ".json"),encode(spec))
    streams = {}
    for label, (first,last) in PERIODS.items():
        body = dict(kind="experiment",code=VERSION,symbols=list(NAMES),universe_on="2026-12-28",
                    idea="М5. Семь бумаг, доступный до открытия объём и права на дивиденды. Участок "+label,
                    parameters=dict(registration=proof,source=source,part=label,history=True,holdout=False,
                                    tests=len(list(grid(label))),comparison="удержание",hours=24),
                    cost_model="Учебная М4, исторические лоты и шаг цены по протоколу",
                    periods=[dict(name=label,start=first,end=last)],metrics=STATS)
        cmd = StudyPlan(job="seven-"+label+"-"+proof,body=body)
        streams[label] = ledger.submit(book,cmd)["stream"]
    return proof, streams


def record(stream, run, score=None, error=None, book=BOOK):
    history = ledger.history(book,stream)
    values = {name:score[name] for name in STATS} if score is not None else {}
    for e in history["events"][1:]:
        prev = e["body"]
        if prev["parameters"]["cell"]==run.key and prev["status"]=="finished":
            if not error:
                if prev["metrics"]!=values:
                    raise ValueError("Разница с сохранённой попыткой М5")
                return
    previous = history["summary"]["head"]
    data = dict(kind="attempt",code=VERSION,parameters=dict(cell=run.key),
                status="failed" if error else "finished",metrics=values,
                note=error or "Изученная история М5. Учебная проверка без допуска.")
    cmd = Command(job="seven-"+digest([stream,previous,data]),previous=previous,body=data)
    ledger.submit(book,cmd)


if __name__ == "__main__":
    *_, source = source_data()
    key, streams = register(source)
    print(key, len(streams), ledger.audit(BOOK))
