"""H2. Запланированные портфели и независимая сверка операций."""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal as D
import json
import sys
from typing import Literal
import zlib

from backtesting.continuity import Tape
from backtesting.exit_rules import Managed, RULES
from backtesting.horizon import Venue
from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from market_data.moex_hours import hours
from market_data.snapshots import ROOT, digest, encode
from research import shorts, horizon_index, horizon_extra
from research.exit_data import HOME, inputs, NAMES, PANEL_KEY
from research.horizon import PREVIOUS, STUDY
from research.m1 import save
from research.pa_moex import DATES, FEES, STRESS, file
from research.short_plan import (METRICS, SOURCE, StudyExperiment, StudyPlan,
                                  source, ledger, attempt, audit)
from trend_models.horizon import regime

VERSION="exit-1"
DOC=ROOT/"docs/EXIT_PROTOCOL.md"
PROTOCOL="e0b29cdfd9b14ac773284a46471b4aa9767a6222071ed65155c6b771b4650113"
BOOK=ROOT/"data/journals/m678/exit.sqlite"
FIELDS=(*METRICS,"moves","portions","filtered","proof")


class Plan(StudyExperiment):
    code: Literal["exit-1"]


class Register(StudyPlan):
    body: Plan


def grid():
    for f in FEES:
        for model in RULES:
            for p in DATES:
                for side in (("both","long","short") if p=="all" else ("both",)):
                    yield Test(p,f,version=model,side=side)
            if model in ("add","even"):
                for case in STRESS:
                    yield Test("all",f,version=model,case=case)


def register():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Неверный протокол")
    cfg=dict(protocol=PROTOCOL,version=VERSION,source=SOURCE,previous=horizon_extra.PRIMARY,
             panel=PANEL_KEY,tests=[t.key for t in grid()],metrics=FIELDS)
    root=HOME/digest(cfg)
    (root/"runs").mkdir(parents=True,exist_ok=True)
    save(root/"registration.json",encode(cfg))
    streams={}
    for name,label in RULES.items():
        plan=Plan(kind="experiment",code=VERSION,idea=label,universe_on="2026-12-29",symbols=list(NAMES),
            parameters=dict(source=SOURCE,registration=root.name,holdout=False),
            periods=[dict(name=k,start=a,end=b) for k,(a,b) in DATES.items()],metrics=list(FIELDS),
            cost_model="Минуты М5 и условия БКС из H1, заём условный")
        cmd=Register(job="exit-"+digest([root.name,name]),body=plan)
        streams[name]=ledger.submit(BOOK,cmd)["stream"]
    return root,streams


def prepare(data):
    horizon_index.recover(data)
    old=json.loads((PREVIOUS/(PREVIOUS/"registration").read_text()/"study.json").read_bytes())
    if digest(old)!=STUDY:
        raise ValueError("Изменился PA-RU-1")
    v=Venue(source(),old["records"],data,{})
    v.two=defaultdict(list)
    for a in old["alerts"]:
        d,tag=a["known"][:10],a["known"][11:16]
        if a["size"]==2 and d in v.main and hours(d,primary=True).contains(tag):
            v.two[a["symbol"],d,a["side"]].append(tag)
    v.regimes={}
    lookup={}
    for i,d in enumerate(data["dates"]):
        prior=data["benchmark"][max(i-19,0):i+1]
        lookup[d]=regime(prior) if len(prior)==20 and all(prior) else None
    recent=None
    for d in sorted(v.days):
        recent=lookup.get(d,recent)
        v.regimes[d]=recent
    v.atr={}
    for s in NAMES:
        hist=[]
        prev=None
        for d in sorted(v.main):
            if len(hist)>=14:
                v.atr[s,d]=sum(hist[-14:])/14
            row=v.rows[s][d]
            hi,lo,close=[D(str(row[k])) for k in ("high","low","close")]
            if prev is not None:
                hist.append(max(hi,prev)-min(lo,prev))
            prev=close
    return v


def evaluate(v,tape,t,prior,*,account_type=Managed):
    account=account_type(v,tape,t)
    days=[account.tick(*a) for a in v.schedule(t)]
    counts,deals=shorts.verify(v,tape,t,days,entry_check=account.entry_check)
    score=shorts.score(t,days,counts,deals)
    control=t.key in prior
    if control and prior[t.key]["daily_proof"]!=score["daily_proof"]:
        raise ValueError("Изменился контроль H1 "+t.key)
    for row in days:
        for event in row["events"]:
            if event["kind"]=="entry" and (event["source"].split("/")[1]>=row["day"]
                    or row["factor"]=="0" or event["symbol"]==t.omit):
                raise ValueError("Недопустимый вход")
    raw=plain(dict(days=days,log=account.log))
    score.update(model=t.version,key=t.key,proof=digest(raw),control=control,
        reference=replace(t,version="add").key,filtered=sum(x["kind"]=="filter" for x in account.log),
        moves=sum(x["kind"]=="move" for x in account.log),
        portions=sum(e.get("reason")=="Часть" for r in days for e in r["events"]))
    return score,encode(raw)


def run(verify):
    root,streams=register()
    print(root.name,len(list(grid())),flush=True)
    _,previous=horizon_extra.primary()
    v=prepare(inputs())
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            stream=streams[t.version]
            try:
                stats,body=evaluate(v,tape,t,previous["results"])
                path=file(root,t)
                if not verify:
                    save(path,zlib.compress(body,level=2))
                if zlib.decompress(path.read_bytes())!=body:
                    raise ValueError(t.key)
                if not verify:
                    attempt(stream,t,stats,book=BOOK,code=VERSION,fields=FIELDS)
                results[t.key]=stats
            except Exception as exc:
                if not verify:
                    attempt(stream,t,error=str(exc)[:500],book=BOOK,code=VERSION,fields=FIELDS)
                print(t.key,flush=True)
                raise
            if len(results)%14==0:
                print(len(results),t.key,flush=True)
    failed,ledger_proof=audit(streams,results,BOOK,fields=FIELDS)
    report=encode(dict(version=VERSION,registration=root.name,results=results,failed=failed,
                       ledger=ledger_proof,regimes=v.regimes,admission=False))
    if not verify:
        save(root/"study.json",report)
        save(HOME/"registration",root.name.encode())
    if (root/"study.json").read_bytes()!=report:
        raise ValueError("Не совпадает расчёт")
    print("OK",len(results),len(failed),sum(x["control"] for x in results.values()),digest(json.loads(report)))


if __name__=="__main__":
    run("--verify" in sys.argv)
