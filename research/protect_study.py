"""H5. Декларация до запуска, журнал М2, независимый пересчёт дневных счетов."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import sys
from typing import Literal
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.protect import RULES, RETRY, Minute
from market_data.snapshots import ROOT, digest, encode
from research import exit_study, fractal_study, fractal_report
from research.exit_data import NAMES
from research.m1 import save
from research.pa_moex import DATES, FEES, STRESS, file
from research.short_plan import StudyExperiment, StudyPlan, attempt, audit, ledger
from trend_models.price_action import candles
from trend_models.protect import snapshots
from research import target_report, target_fixed

HOME = ROOT/"data/research/protect_20261230"
BOOK = ROOT/"data/journals/m678/protect.sqlite"
DOC = ROOT/"docs/PROTECT_PROTOCOL.md"
VERSION = "protect-1"
PROTOCOL = "be59512c837528ffb1ca6deb967386e8c3c2c0d2069982293ee5f04637a7c08e"


class Design(StudyExperiment):
    code: Literal["protect-1"]


class Register(StudyPlan):
    body: Design


def grid():
    for f in FEES:
        for name in RULES:
            for period in DATES:
                for side in (("both","long","short") if period=="all" else ("both",)):
                    yield Test(period,f,version=name,side=side)
            for case in STRESS:
                yield Test("all",f,version=name,case=case)


def config():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Изменён протокол H5")
    return dict(version=VERSION,protocol=PROTOCOL,previous=target_report.STUDY,
                market=fractal_study.config(),tests=[t.key for t in grid()])


def register():
    cfg=config()
    root=HOME/digest(cfg)
    (root/"runs").mkdir(parents=True,exist_ok=True)
    save(root/"registration.json",encode(cfg))
    streams={}
    for name,label in RULES.items():
        body=Design(kind="experiment",code=VERSION,idea=label,universe_on="2026-12-30",
                    symbols=list(NAMES),parameters=dict(registration=root.name,holdout=False),
                    periods=[dict(name=k,start=a,end=b) for k,(a,b) in DATES.items()],
                    metrics=list(exit_study.FIELDS),cost_model="М5, тарифы и риск H3")
        request=Register(job="protect-"+digest([root.name,name]),body=body)
        streams[name]=ledger.submit(BOOK,request)["stream"]
    return root,streams


def prepare():
    venue,_ = fractal_study.prepare()
    venue.context = {}
    for s in NAMES:
        prices = venue.rows[s]
        rows = candles((d,*(prices[d][k] for k in ("open","high","low","close"))) for d in sorted(venue.main))
        blocked = {day for symbol,day in venue.blocked if symbol==s}
        venue.context.update({(s,x.day):x for x in snapshots(rows,blocked)})
    return venue


class Matched(target_fixed.LockedEntries,Minute):
    pass


def fixed(verify):
    target_fixed.run(verify,prepare=prepare,account_type=Matched,models=[m for m in RULES if m not in RETRY],home=HOME)


def calculate(root,cases,verify):
    prior={**fractal_report.read()[1]["results"],**target_report.read()[1]}
    venue=prepare()
    result={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for i,t in enumerate(cases):
            score,body=exit_study.evaluate(venue,tape,t,prior,account_type=Minute)
            path=file(root,t)
            if not verify:
                save(path,zlib.compress(body,level=2))
            if zlib.decompress(path.read_bytes())!=body:
                raise ValueError("Расхождение счёта "+t.key)
            result[t.key]=score
            if i%10==0 or i==len(cases)-1:
                print(t.key,i+1,len(cases),flush=True)
    return result


def run(verify=False, workers=1):
    root,streams=register()
    cases=list(grid())
    print(root,len(cases),flush=True)
    if workers==1:
        result=calculate(root,cases,verify)
    else:
        # Воркеры читают неизменяемые архивы. Пишет в журнал только родитель.
        result={}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks=[pool.submit(calculate,root,cases[i::workers],verify) for i in range(workers)]
            for task in tasks:
                result.update(task.result())
    if not verify:
        for t in cases:
            attempt(streams[t.version],t,result[t.key],book=BOOK,code=VERSION,fields=exit_study.FIELDS)
    failures,proof=audit(streams,result,BOOK,fields=exit_study.FIELDS)
    obj=dict(registration=root.name,ledger=proof,failed=failures,results=result)
    if not verify:
        save(root/"study.json",encode(obj))
    if failures or json.loads((root/"study.json").read_bytes())!=obj:
        raise ValueError("Не совпал выпуск H5")
    print("OK",len(result),sum(x["control"] for x in result.values()),digest(obj))


if __name__=="__main__":
    if "--fixed" in sys.argv:
        fixed("--verify" in sys.argv)
    else:
        run("--verify" in sys.argv,6 if "--parallel" in sys.argv else 1)
