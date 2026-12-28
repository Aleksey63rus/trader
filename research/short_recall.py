"""Отдельная серия по вопросу о доступности займа в 2022 году."""
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.borrow import Account,Venue
from backtesting.continuity import Tape
from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT,digest,encode
from research.m1 import save
from research.short_plan import (VERSION,HOME,NAMES,SOURCE,METRICS,Case,ShortDesign,Register,
                                 attempt,audit,source,spec,ledger)
from research.shorts import verify,score,path

DOC=ROOT/"docs/M678_SHORT_RECALL.md"
BOOK=ROOT/"data/journals/m678/recall.sqlite"


class Shock(Case):
    @property
    def rate(self):
        return D(14)


class Recalled(Account):
    def mark_open(self,d,session):
        super().mark_open(d,session)
        if d=="2022-03-24" and self.t.case=="recall":
            for s,p in self.book.items():
                if p.side<0:
                    self.exit[s]="Отзыв"


def cases():
    for fee in ("investor","trader"):
        for side in ("short","both"):
            for size in ("rules","capacity"):
                for lev in (1,2):
                    for stress in ("recall","block22"):
                        yield Shock("2022","pair",fee,side,lev,size,stress)


def design():
    return dict(protocol=digest(DOC.read_text(encoding="utf8")),base=digest(spec()),
                source=SOURCE,after_review=True,trials=[t.key for t in cases()])


def get():
    key=digest(design())
    report=json.loads((HOME/key/"study.json").read_bytes())
    if (report["registration"]!=key or report["ledger"]!=ledger.audit(BOOK)
        or set(report["results"])!=set(design()["trials"])):
        raise ValueError("Не подтверждена сверка за 2022 год")
    return report


def run(repeat=False):
    key=digest(design())
    save(HOME/(key+".json"),encode(design()))
    body=ShortDesign(kind="experiment",idea="Зависимость от наличия займа в 2022 году",
        code=VERSION,universe_on="2026-12-28",symbols=list(NAMES),
        parameters=dict(registration=key,after_review=True,source=SOURCE),
        periods=[dict(name="2022",start="2022-01-01",end="2022-12-31")],metrics=list(METRICS),
        cost_model="БКС, 14% годовых, условия 2022 по отдельному протоколу")
    stream=ledger.submit(BOOK,Register(job="recalled-"+key,body=body))["stream"]
    run_series(key,stream,cases(),Recalled,BOOK,get,repeat)


def run_series(key,stream,trials,account,book,reader,repeat):
    venue=Venue(source())
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in trials:
            try:
                a=account(venue,tape,t)
                curve=[a.tick(*row) for row in venue.schedule(t)]
                counts,deals=verify(venue,tape,t,curve)
                stats=score(t,curve,counts,deals)
                if a.guard.wait is not None:
                    stats["resumes"]=a.guard.resumes
                raw=encode(plain(dict(days=curve,deals=deals)))
                if not repeat:
                    save(path(key,t),zlib.compress(raw,level=2))
                if zlib.decompress(path(key,t).read_bytes())!=raw:
                    raise ValueError("Несовпадение расчёта")
                if not repeat:
                    attempt(stream,t,stats,book=book)
                results[t.key]=stats
            except Exception as exc:
                if not repeat:
                    attempt(stream,t,error=f"{type(exc).__name__} {exc}"[:1000],book=book)
                raise
    failed,journal=audit({"extra":stream},results,book)
    out=dict(registration=key,results=results,ledger=journal,failed=failed)
    if repeat:
        if digest(reader())!=digest(out):
            raise ValueError("Расхождение дополнительной серии")
    else:
        save(HOME/key/"study.json",encode(out))
    print(key,journal,failed)


if __name__=="__main__":
    run("--verify" in sys.argv)
