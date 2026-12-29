"""Воспроизводимые счета PA-RU-1. Запуск только из командной строки."""
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
from typing import Literal
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Portfolio, StudyMarket, Test, LABELS, ORDERS
from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT, digest, encode
from research import pa_hours, short_lab, shorts
from research.m1 import save
from research.pa_hours import HOME
from research.short_lab_plan import SPAN, Trial, FEES
from research.short_plan import (SOURCE,NAMES,StudyExperiment,StudyPlan,attempt,audit,ledger,source,METRICS)

VERSION = "pa-ru-1"
DOC = ROOT/"docs/PA_MOEX_PROTOCOL.md"
PROTOCOL = "57bfd9421833db242bcc298381fc9ce313433faa50a3bff10f750f42fe21441a"
HOURS = "6eb5ab06d912002ce1e09006d18abaf1b8a9d9f2efe0f399271e888d9f76a081"
BOOK = ROOT/"data/journals/m678/pa_ru.sqlite"
DATES = {k:SPAN[k] for k in ("all","A","B","2022","index")}
FIELDS = (*METRICS,"early","turnover","issued","proof")
STRESS = ("double","block22",*("no-"+s for s in NAMES))


class Plan(StudyExperiment):
    code: Literal["pa-ru-1"]


class Command(StudyPlan):
    body: Plan


def grid():
    for fee in FEES:
        for name in LABELS:
            for period in DATES:
                for side,level in ([("both",1),("long",1),("short",1),("short",2),("both",2)]
                                   if period=="all" else [("both",1)]):
                    yield Test(period,fee,side=side,leverage=level,version=name)
            if name in ("base","fib_exit","move","fixed","exit","add"):
                for case in STRESS:
                    yield Test("all",fee,case=case,version=name)


def register():
    if digest(DOC.read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменился протокол")
    config = dict(protocol=PROTOCOL,hours=HOURS,base=SOURCE,periods=DATES,version=VERSION,
                  tests=[x.key for x in grid()],fields=FIELDS)
    key = digest(config)
    folder = HOME/key
    (folder/"runs").mkdir(exist_ok=True,parents=True)
    save(HOME/(key+".json"),encode(config))
    records = {}
    for t in grid():
        group = t.period,t.tariff,t.version
        if group in records:
            continue
        lo,hi=DATES[t.period]
        plan=Plan(kind="experiment",code=VERSION,idea=LABELS[t.version]+" · "+t.period+" · "+t.tariff,
                  universe_on="2026-12-29",symbols=list(NAMES),
                  parameters=dict(source=SOURCE,registration=key,holdout=False),
                  periods=[dict(name=t.period,start=lo,end=hi)],metrics=list(FIELDS),
                  cost_model="Модель БКС 01.12.2026, расходы займа и фактический объём")
        cmd=Command(job="paru-"+digest([key,group]),body=plan)
        records[group]=ledger.submit(BOOK,cmd)["stream"]
    return key,records


def file(folder,t):
    return folder/"runs"/(t.key.replace("/","-")+".z")


def compare_base(t,score,old):
    ref=Trial(t.period,t.tariff,side=t.side,leverage=t.leverage,case=t.case)
    if t.side=="long":
        ref=ref.purchases()
    if ref.key in old:
        if score["daily_proof"]!=old[ref.key]["daily_proof"]:
            raise ValueError("Расхождение контрольного счёта "+t.key)
        return True
    return False


def calculate(market,tape,t,old):
    account = Portfolio(market,tape,t)
    curve = [account.tick(*day) for day in market.schedule(t)]
    counts,deals = shorts.verify(market,tape,t,curve,entry_check=account.entry_check)
    result = shorts.score(t,curve,counts,deals)
    if t.version=="base":
        result["control"] = compare_base(t,result,old)
    turnover = sum(e["quantity"]*e["price"] for r in curve for e in r["events"] if e["kind"] in ("entry","exit"))
    orders = account.attempts
    for r in curve:
        for e in r["events"]:
            if e["kind"]=="entry" and (e["source"].split("/")[1]>=r["day"] or r["factor"]=="0" or e["symbol"]==t.omit):
                raise ValueError("Неверное время или допуск")
    if t.version in ORDERS and any(x["count"]>3 or x["day"]<=x["signal"] for x in orders):
        raise ValueError("Неверная длительность условия")
    raw = plain(dict(days=curve,deals=deals,orders=orders,early=account.extras))
    result.update(model=t.version,early=len(set(x["source"] for x in account.extras)),issued=len(orders),
                  turnover=float(turnover),proof=digest(raw),key=t.key)
    return result, encode(raw)


def run(verify=False):
    key,streams=register()
    print("Registration",key,len(list(grid())),flush=True)
    folder=HOME/key
    inputs=source()
    hourly=pa_hours.prepare(inputs)
    if hourly["key"]!=HOURS:
        raise ValueError("Неверный часовой срез")
    alerts,quality=pa_hours.signals(hourly)
    print("Hourly observations",len(alerts),flush=True)
    market=StudyMarket(inputs,alerts)
    old=short_lab.load()["results"]
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            stream=streams[t.period,t.tariff,t.version]
            try:
                summary,raw=calculate(market,tape,t,old)
                path=file(folder,t)
                if not verify:
                    save(path,zlib.compress(raw,level=2))
                if zlib.decompress(path.read_bytes())!=raw:
                    raise ValueError("Не совпал повтор "+t.key)
                if not verify:
                    attempt(stream,t,summary,book=BOOK,code=VERSION,fields=FIELDS)
                results[t.key]=summary
            except Exception as exc:
                print("Failure",t.key,flush=True)
                if not verify:
                    attempt(stream,t,error=str(exc)[:500],book=BOOK,code=VERSION,fields=FIELDS)
                raise
            if len(results)%20==0:
                print(len(results),t.key,flush=True)
    failed,log=audit(streams,results,BOOK,fields=FIELDS)
    study=dict(version=VERSION,registration=key,source=SOURCE,hours=HOURS,quality=quality,
               alerts=alerts,records=market.notes,results=results,admission=False,failed=failed,ledger=log)
    path=folder/"study.json"
    if not verify:
        save(path,encode(study))
        save(HOME/"registration",key.encode())
    if path.read_bytes()!=encode(study):
        raise ValueError("Различия в отчёте")
    print("OK",digest(study),len(results),len(failed),flush=True)


if __name__=="__main__":
    run("--verify" in sys.argv)
