"""H4. Декларация до запуска, журнал М2, независимый пересчёт дневных счетов."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import date,timedelta
import json
import sys
from typing import Literal
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.targets import RULES, EXTRA, Targets
from market_data.snapshots import ROOT, digest, encode
from research import exit_study, fractal_study, fractal_report
from research.exit_data import NAMES
from research.m1 import save
from research.pa_moex import DATES, FEES, STRESS, file
from research.short_plan import StudyExperiment, StudyPlan, attempt, audit, ledger
from trend_models.fractal_stop import turns
from trend_models.targets import swings

HOME = ROOT/"data/research/target_20261230"
BOOK = ROOT/"data/journals/m678/target.sqlite"
DOC = ROOT/"docs/TARGET_PROTOCOL.md"
VERSION = "target-1"
PROTOCOL = "ed350df7520f4607ff1c21d5ae2aa051156903da639e858c927e5ab4c775a908"


class Design(StudyExperiment):
    code: Literal["target-1"]


class Register(StudyPlan):
    body: Design


def grid():
    for f in FEES:
        for name in RULES:
            for period in DATES:
                for side in (("both","long","short") if period=="all" else ("both",)):
                    yield Test(period,f,version=name,side=side)
            if name in EXTRA:
                for case in STRESS:
                    yield Test("all",f,version=name,case=case)


def config():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Изменён протокол H4")
    return dict(version=VERSION,protocol=PROTOCOL,previous=fractal_report.PRIMARY,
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
        request=Register(job="target-"+digest([root.name,name]),body=body)
        streams[name]=ledger.submit(BOOK,request)["stream"]
    return root,streams


def prepare():
    venue,_=fractal_study.prepare()
    venue.swings={}
    days=sorted(venue.main)
    for s in NAMES:
        prices=venue.rows[s]
        bars=((d+" 00:00",(date.fromisoformat(d)+timedelta(days=1)).isoformat()+" 00:00",
               prices[d]["high"],prices[d]["low"]) for d in days)
        venue.swings[s]=swings(turns(bars,24),days,prices)
    return venue


def calculate(root,cases,verify):
    prior=fractal_report.read()[1]["results"]
    venue=prepare()
    result={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for i,t in enumerate(cases):
            score,body=exit_study.evaluate(venue,tape,t,prior,account_type=Targets)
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
        raise ValueError("Не совпал выпуск H4")
    print("OK",len(result),sum(x["control"] for x in result.values()),digest(obj))


if __name__=="__main__":
    run("--verify" in sys.argv,4 if "--parallel" in sys.argv else 1)
