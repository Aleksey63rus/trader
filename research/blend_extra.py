"""Отдельное исследование после просмотра основной сетки. Исходный журнал неизменен."""
import json
import sys
import zlib
from contextlib import ExitStack

from backtesting.blend import Market
from backtesting.continuity import Tape
from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT,digest,encode
from research.blend import load,one,path,saved
from research.blend_plan import (HOME,NAMES,VERSION,PERIODS,STRESS,Trial,FIELDS,Registration,
                                 Design,source,record,audit,ledger)
from research.m1 import save

DOC=ROOT/"docs/M678_CORR_CHECK.md"
BOOK=ROOT/"data/journals/m678/corr.sqlite"
PERIODS_EXTRA=("all","A","B")


class Filtered(Trial):
    extra_filter="corr"

    @property
    def key(self):
        return f"{self.period}/pair/corr-{self.mode}"


def grid_extra():
    for p in PERIODS_EXTRA:
        for v in STRESS:
            yield Filtered(p,"pair",v)


def plan_extra(data):
    return dict(protocol=digest(DOC.read_text(encoding="utf8")),main=digest(data),
                trials=[t.key for t in grid_extra()],after_review=True)


def register_extra(data,home=HOME,book=BOOK):
    plan=plan_extra(data)
    key=digest(plan)
    home.mkdir(parents=True,exist_ok=True)
    save(home/(key+".json"),encode(plan))
    body=Design(kind="experiment",idea="Проверка корреляции после просмотра объединений",
                code=VERSION,universe_on="2026-12-28",symbols=list(NAMES),
                parameters=dict(registration=key,holdout=False,count=len(plan["trials"]),after_review=True),
                cost_model="Как в исходной сетке объединений М6–М8",
                periods=[dict(name=p,start=PERIODS[p][0],end=PERIODS[p][1]) for p in PERIODS_EXTRA],
                metrics=list(FIELDS))
    return key,ledger.submit(book,Registration(job="corr-"+key,body=body))["stream"]


def read_extra(data):
    key=digest(plan_extra(data))
    out=json.loads((HOME/key/"checks.json").read_bytes())
    if (key!=out["registration"] or out["ledger"]!=ledger.audit(BOOK) or
        set(out["results"])!={t.key for t in grid_extra()}):
        raise ValueError("Нет отдельной сверки корреляции")
    return out


def run(verify):
    data=load()
    key,stream=register_extra(data)
    results={}
    market=Market(source())
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid_extra():
            try:
                curve,stats=one(market,tape,t)
                if not verify:
                    save(path(key,t),zlib.compress(encode(plain(curve)),level=3))
                if digest(saved(key,t))!=stats["daily_proof"]:
                    raise ValueError("Дневной баланс")
                if not verify:
                    record(stream,t,stats,book=BOOK)
                results[t.key]=stats
            except Exception as exc:
                if not verify:
                    record(stream,t,error=f"{type(exc).__name__} {exc}"[:1100],book=BOOK)
                raise
    failed,journal=audit({"corr":stream},results,BOOK)
    report=dict(registration=key,ledger=journal,failed=failed,results=results)
    if verify:
        if digest(report)!=digest(read_extra(data)):
            raise ValueError("Изменился повторный расчёт")
    else:
        save(HOME/key/"checks.json",encode(report))
    print(key,journal,failed)


if __name__=="__main__":
    run("--verify" in sys.argv)
