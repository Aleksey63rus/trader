"""Отдельная проверка двух сроков возобновления М5 на счетах БКС."""
import json
import sys

from backtesting.borrow import Account
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.short_plan import VERSION, HOME, NAMES, SOURCE, METRICS, ShortDesign, Register, spec, ledger
from research.short_recall import Shock, run_series

BOOK = ROOT/"data/journals/m678/short_restart.sqlite"
DOC = ROOT/"docs/M678_SHORT_RESTART.md"


class Resume(Shock):
    @property
    def reference(self):
        return super().reference + "/" + self.case


class PausedAccount(Account):
    def __init__(self, venue, tape, t):
        super().__init__(venue, tape, t)
        self.guard.wait = {"wait20":20, "wait60":60}[t.case]


def cases():
    for pause in ("wait20", "wait60"):
        for fee in ("investor","trader"):
            yield Resume("all","pair",fee,case=pause)
            for side in ("short","both"):
                for size in ("rules","capacity"):
                    for lev in (1,2):
                        yield Resume("all","pair",fee,side,lev,size,pause)


def design():
    return dict(protocol=digest(DOC.read_text(encoding="utf8")), base=digest(spec()),
                source=SOURCE, after_review=True, trials=[t.key for t in cases()])


def get():
    key = digest(design())
    report = json.loads((HOME/key/"study.json").read_bytes())
    if (report["registration"]!=key or report["ledger"]!=ledger.audit(BOOK)
            or set(report["results"])!=set(design()["trials"])):
        raise ValueError("Не подтверждена проверка пауз")
    return report


def run(repeat=False):
    key = digest(design())
    save(HOME/(key+".json"),encode(design()))
    body = ShortDesign(kind="experiment",idea="Возобновление через 20 или 60 сессий",
        code=VERSION,universe_on="2026-12-28",symbols=list(NAMES),
        parameters=dict(registration=key,after_review=True,source=SOURCE),
        periods=[dict(name="all",start="2017-02-01",end="2026-12-26")],metrics=list(METRICS),
        cost_model="БКС, 14% годовых, возобновление по условиям М5")
    stream = ledger.submit(BOOK,Register(job="restart-"+key,body=body))["stream"]
    run_series(key,stream,cases(),PausedAccount,BOOK,get,repeat)


if __name__=="__main__":
    run("--verify" in sys.argv)
