"""Зарегистрированный расчёт H1, без доступа из веб-запроса."""
from contextlib import ExitStack
from dataclasses import replace
import json
import sys
from typing import Literal
import zlib

from backtesting.continuity import Tape
from backtesting.horizon import Account, Venue, LABELS
from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT, digest, encode
from research import horizon_frames, shorts
from research.horizon_data import HOME, VERSION, PROTOCOL, load
from research.m1 import save
from research.pa_moex import HOME as PREVIOUS, DATES, FEES, STRESS, file
from research.pa_moex_publish import STUDY
from research.short_plan import (SOURCE, NAMES, StudyExperiment, StudyPlan, attempt, audit, ledger,
                                 source, METRICS)

BOOK = ROOT/"data/journals/m678/horizon.sqlite"
PANEL_KEY = "fe48b192fa545c193e8a8f77241de9d7a77f411f021057bf4e549332762aa067"
FIELDS = (*METRICS,"ready","reserved","turnover","proof")


class Plan(StudyExperiment):
    code: Literal["horizon-1"]


class Command(StudyPlan):
    body: Plan


def grid():
    for fee in FEES:
        for name in LABELS:
            for period in DATES:
                for side in (("both","long","short") if period=="all" else ("both",)):
                    yield Test(period,fee,side=side,version=name)
            if name in ("turn","chain"):
                for scenario in STRESS:
                    yield Test("all",fee,case=scenario,version=name)


def register(frame_key):
    config=dict(version=VERSION,source=SOURCE,protocol=PROTOCOL,universe=PANEL_KEY,
                hours=frame_key,previous=STUDY,trials=[t.key for t in grid()],metrics=FIELDS)
    key=digest(config)
    folder=HOME/key
    (folder/"runs").mkdir(parents=True,exist_ok=True)
    save(folder/"registration.json",encode(config))
    streams={}
    for t in grid():
        group=t.tariff,t.version
        if group in streams:
            continue
        plan=Plan(kind="experiment",code=VERSION,idea=LABELS[t.version]+" · "+t.tariff,
                  universe_on="2026-12-29",symbols=list(NAMES),
                  parameters=dict(source=SOURCE,registration=key,holdout=False),
                  periods=[dict(name=k,start=a,end=b) for k,(a,b) in DATES.items()],metrics=list(FIELDS),
                  cost_model="М4, БКС 01.12.2026, минутные исполнения, условный заём")
        cmd=Command(job="horizon-"+digest([key,group]),body=plan)
        streams[group]=ledger.submit(BOOK,cmd)["stream"]
    return folder,streams


def calculate(venue,tape,t,previous,*,account_type=Account):
    account=account_type(venue,tape,t)
    days=[account.tick(*r) for r in venue.schedule(t)]
    counts,deals=shorts.verify(venue,tape,t,days,entry_check=account.entry_check)
    score=shorts.score(t,days,counts,deals)
    if t.key in previous and score["daily_proof"]!=previous[t.key]["daily_proof"]:
        raise ValueError("Изменён контроль "+t.key)
    for row in days:
        for e in row["events"]:
            if e["kind"]=="entry" and (e["source"].split("/")[1]>=row["day"] or row["factor"]=="0"
                                      or e["symbol"]==t.omit):
                raise ValueError("Недопустимый вход")
    nominal = sum(e["quantity"]*e["price"] for row in days for e in row["events"] if e["kind"] in ("entry","exit"))
    checks = account.checks
    raw=plain(dict(days=days,checks=checks))
    control = replace(t,version="turn" if t.version in ("large","small","chain","turn") else "base")
    score.update(key=t.key,model=t.version,reference=control.key,ready=sum(bool(x["trigger"]) for x in checks),
        reserved=len(checks),filled=sum(x["filled"] for x in checks),turnover=float(nominal),
        proof=digest(raw),control=t.key in previous)
    return score,encode(raw)


def run(verify=False):
    data,key=load()
    if key!=PANEL_KEY:
        raise ValueError("Другая история состава рынка")
    old=json.loads((PREVIOUS/(PREVIOUS/"registration").read_text()/"study.json").read_bytes())
    if digest(old)!=STUDY:
        raise ValueError("Проверьте PA-RU-1")
    inputs=source()
    frames,fingerprint=horizon_frames.prepare(inputs)
    folder,streams=register(fingerprint)
    print(folder.name,len(list(grid())),fingerprint,flush=True)
    market=Venue(inputs,old["records"],data,frames)
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            stream=streams[t.tariff,t.version]
            try:
                stats,payload=calculate(market,tape,t,old["results"])
                path=file(folder,t)
                if not verify:
                    save(path,zlib.compress(payload,level=2))
                if zlib.decompress(path.read_bytes())!=payload:
                    raise ValueError("Не совпала история счёта "+t.key)
                if not verify:
                    attempt(stream,t,stats,book=BOOK,code=VERSION,fields=FIELDS)
                results[t.key]=stats
            except Exception as exc:
                print("Ошибка",t.key,flush=True)
                if not verify:
                    attempt(stream,t,error=str(exc)[:500],book=BOOK,code=VERSION,fields=FIELDS)
                raise
            if len(results)%20==0:
                print(len(results),t.key,flush=True)
    failed,log=audit(streams,results,BOOK,fields=FIELDS)
    report=encode(dict(version=VERSION,registration=folder.name,frames=fingerprint,
                      results=results,failed=failed,ledger=log,admission=False))
    if not verify:
        save(folder/"study.json",report)
        save(HOME/"registration",folder.name.encode())
    if (folder/"study.json").read_bytes()!=report:
        raise ValueError("Различия в расчёте")
    print("OK",len(results),len(failed),sum(x["control"] for x in results.values()),digest(json.loads(report)))


if __name__=="__main__":
    run("--verify" in sys.argv)
