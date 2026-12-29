"""Отдельная регистрация и набор сопоставимых счетов для нового шорта."""
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal

from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.short_plan import (METRICS, NAMES, PERIODS, SOURCE, StudyExperiment, StudyPlan,
                                 ledger, spec as prior)
from research.short_years import YEARS

VERSION = "short-lab-1"
HOME = ROOT/"data/research/m678_short_lab_20261229"
BOOK = ROOT/"data/journals/m678/short_lab.sqlite"
DOC = ROOT/"docs/M678_SHORT_LAB_PROTOCOL.md"
SPAN = {**PERIODS, "index": ("2020-08-01", PERIODS["all"][1]), **YEARS}
FEES = ("investor", "trader")
GATES = ("open", "known", "bear", "weak", "both")
GUARDS = ("step", "lock", "wait20", "wait60")
STRESS = ("free", "double", *("no-"+s for s in NAMES))
DRAWS, TESTS = 1_000_000, 10_000
FIELDS = (*METRICS, "deal_proof", "resumes", "quarter", "halted", "timed", "delayed")


class Design(StudyExperiment):
    code: Literal["short-lab-1"]


class Registration(StudyPlan):
    body: Design


@dataclass(frozen=True)
class Trial:
    period: str
    tariff: str
    guard: str = "step"
    name: str = "both"
    horizon: int = 3
    side: str = "both"
    leverage: int = 1
    case: str = "base"
    model = "pair"
    mode = "base"
    sizing = "rules"

    @property
    def key(self):
        return "/".join(map(str, (self.period, self.tariff, self.guard, self.name,
                                  self.horizon, self.side, self.leverage, self.case)))

    @property
    def reference(self):
        return self.purchases().key

    def purchases(self):
        return replace(self, name="long", horizon=-1, side="long", leverage=1)

    @property
    def rate(self):
        return Decimal({"free":0, "double":28}.get(self.case, 14))

    @property
    def omit(self):
        return self.case[3:] if self.case.startswith("no-") else None


def grid():
    for p in SPAN:
        for fee in FEES:
            for guard in (("step",) if p in YEARS else GUARDS):
                start = Trial(p, fee, guard)
                yield start.purchases()
                full = guard == "step" and p not in YEARS
                variants = [("mirror", -1)] + [
                    (g,h) for g in (GATES if full else ("open","both"))
                    for h in (range(6) if full else (0,3))]
                for gate, days in variants:
                    for side in ("short", "both"):
                        for level in (1,2):
                            yield Trial(p, fee, guard, gate, days, side, level)
            if p in ("all", "A", "B", "index"):
                for stress in STRESS:
                    extra = Trial(p, fee, case=stress)
                    yield from (extra.purchases(), replace(extra, side="short"), extra)


def spec():
    return dict(version=VERSION, protocol=digest(DOC.read_text(encoding="utf8")),
                previous=digest(prior()), source=SOURCE, dates=SPAN, fields=FIELDS,
                trials=[t.key for t in grid()], draws=DRAWS, tests=TESTS)


def register():
    return register_series(spec(),grid(),BOOK,"Шорт после отскока и контроль режима рынка")


def register_series(data,trials,book,idea):
    key = digest(data)
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    save(HOME/(key+".json"), encode(data))
    streams = {}
    for t in trials:
        group = (t.period, t.tariff, t.guard, t.name)
        if group in streams:
            continue
        lo, hi = SPAN[t.period]
        body = Design(kind="experiment", idea=idea,
                      code=VERSION, universe_on="2026-12-28", symbols=list(NAMES),
                      parameters=dict(source=SOURCE, registration=key, group="/".join(group), holdout=False),
                      periods=[dict(name=t.period, start=lo, end=hi)], metrics=list(FIELDS),
                      cost_model="БКС по модели 01.12.2026, календарный заём, компенсации и паузы")
        cmd = Registration(job="lab-"+digest([key,group]), body=body)
        streams[group] = ledger.submit(book,cmd)["stream"]
    return key, streams


if __name__ == "__main__":
    print(register()[0], len(spec()["trials"]), ledger.audit(BOOK))
