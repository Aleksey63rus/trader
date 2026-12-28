"""Изолированный журнал повторной проверки М5. Предыдущие протоколы не перезаписываются."""
from dataclasses import dataclass
from typing import Literal

from market_data.continuity import HOME, compare, events, settlements, splits
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.m5_seven_protocol import StudyExperiment, StudyPlan, NAMES
from research.m678_data import read
from scenario_journal import ledger
from scenario_journal.contracts import Command

DOC = ROOT/"docs/M5_CONTINUITY_PROTOCOL.md"
BOOK = ROOT/"data/journals/m5/continuity.sqlite"
VERSION = "continuity-1"
DATES = {"2022":("2022-01-01","2022-12-31"), "bridge":("2021-12-01","2023-01-31"),
         "all":("2017-02-01","2026-12-26")}
MODELS = ("hold","cash","average","momentum","channel","mean","strength","mix","context")
MODES = ("legacy","volume","wait20","wait60","strict","cost","price")
FIELDS = ("net_pct","drawdown_pct","final","daily_proof","fees","friction","buys","income","slices")


class Experiment(StudyExperiment):
    code: Literal["continuity-1"]


class Registration(StudyPlan):
    body: Experiment


@dataclass(frozen=True)
class Trial:
    period: str
    model: str
    variant: str

    @property
    def key(self):
        return "/".join((self.period,self.model,self.variant))

    @property
    def mode(self):
        return "regime" if self.model=="context" else "base"


def grid(p):
    for m in MODELS:
        for v in MODES:
            if m=="cash" and v!="legacy" or m=="hold" and v.startswith("wait"):
                continue
            yield Trial(p,m,v)


def inputs():
    # Дополнительная сверка после регистрации. Она не меняет исходные ряды или набор вариантов.
    splits()
    src,main,payments,ext,key = read()
    days,broker = compare(src)
    real = events(payments)
    settled = settlements(main)
    corrections = {k:v for k,v in settled.items() if "2022-02-24"<=k<="2022-02-25"}
    fingerprint = digest(dict(data=key,broker=broker,dividends=real,scheduled=corrections))
    return (src,main,real,ext,key),days,fingerprint


def register(fingerprint,home=HOME,book=BOOK):
    spec = dict(protocol=digest(DOC.read_text(encoding="utf8")),version=VERSION,source=fingerprint,
                dates=DATES,symbols=NAMES,trials=[t.key for p in DATES for t in grid(p)])
    proof = digest(spec)
    home.mkdir(parents=True,exist_ok=True)
    save(home/(proof+".json"),encode(spec))
    streams = {}
    for p,(lo,hi) in DATES.items():
        body = Experiment(kind="experiment",idea="Непрерывная история с паузой 2022 года. "+p,
             code=VERSION,universe_on="2026-12-28",symbols=list(NAMES),
             parameters=dict(registration=proof,source=fingerprint,holdout=False,count=len(list(grid(p)))),
             cost_model="Параметры М4, контроль фактического объёма, перезапуск по протоколу",
             periods=[dict(name=p,start=lo,end=hi)],metrics=list(FIELDS))
        streams[p] = ledger.submit(book,Registration(job=VERSION+"-"+proof+"-"+p,body=body))["stream"]
    return proof,streams


def record(stream,t,score=None,error=None,book=BOOK):
    h = ledger.history(book,stream)
    old = h["summary"]["head"]
    values = {} if error else {k:score[k] for k in FIELDS}
    for e in h["events"][1:]:
        if e["body"]["parameters"]["trial"]==t.key and e["body"]["status"]=="finished":
            if e["body"]["metrics"]!=values:
                raise ValueError("Изменился расчёт "+t.key)
            return
    body = dict(kind="attempt",code=VERSION,parameters=dict(trial=t.key),status="failed" if error else "finished",
                metrics=values,note=error or "Учебная проверка по 26.12.2026 включительно")
    ledger.submit(book,Command(job="history-"+digest([old,body]),previous=old,body=body))


if __name__=="__main__":
    key,streams=register(inputs()[-1])
    print(key,ledger.audit(BOOK),sum(len(list(grid(p))) for p in DATES))
