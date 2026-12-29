"""Дополнительные расчёты после просмотра PA-RU-1. Первичный выпуск неизменен."""
from bisect import bisect_right
from contextlib import closing, ExitStack
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import StudyMarket, Test
from market_data.moex_hours import hours
from market_data.snapshots import ROOT, digest, encode, readonly
from research import pa_hours
from research.m1 import save, csv_bytes
from research.pa_moex import (DATES, FEES, FIELDS, HOME, HOURS, NAMES, SOURCE, VERSION,
    Command, Plan, attempt, audit, calculate, file, ledger, source)
from research.pa_moex_publish import STUDY

DAY = "2025-04-10"
BOOK = ROOT/"data/journals/m678/pa_ru_hours.sqlite"
INPUT = HOME/"hours-until-1900.json"


def repair(data, inputs):
    """Проверить состав биржевого дня по OHLC и объёму. Сохранить исходные 18 часов."""
    if not INPUT.exists():
        patch = {}
        for s in NAMES:
            with closing(readonly(ROOT/"data/markets"/(s+".sqlite"))) as db:
                def rows(tf):
                    return list(db.execute("""SELECT ts,open,high,low,close,volume FROM candles
                        WHERE timeframe=? AND ts>=? AND ts<? ORDER BY ts""",(tf,DAY,"2025-04-11")))
                candles, minutes = rows("1H"),rows("1M")
                if (pa_hours.roll(candles)!=pa_hours.roll(minutes) or
                    pa_hours.roll(candles[:13])!=pa_hours.roll([x for x in minutes if x[0][11:16]<"19:00"])):
                    raise ValueError("Расходятся часовые и минутные данные "+s)
                patch[s] = candles
        save(INPUT,encode(patch))
    patch = json.loads(INPUT.read_bytes())
    for s in NAMES:
        day = next(x for x in inputs[0][s] if x["date"]==DAY)
        record = data["data"]["symbols"][s]
        full = patch[s]
        if ([r[0] for r in full]!=[DAY+f" {i:02}:00:00" for i in range(6,24)]
                or record["missing"]!=[DAY] or not pa_hours.matches(full[:13],day)):
            raise ValueError("Не совпал срез до вечера "+s)
        record["rows"] = sorted(record["rows"]+full[:13])
        record["missing"] = []
    return digest(patch)


def next_morning(market,alerts):
    dates = sorted(market.main)
    for x in alerts:
        if x["size"]!=8 or x["known"][11:16]<"19:00":
            continue
        index = bisect_right(dates,x["known"][:10])
        if index<len(dates):
            day = dates[index]
            market.ready[x["symbol"],day,"8H",x["side"]] = max("10:00",hours(day,primary=True).start)


def grid():
    for period in DATES:
        for fee in FEES:
            for version in ("2H","4H","8H"):
                yield Test(period,fee,version=version,case="repair")
            yield Test(period,fee,version="8H",case="morning")


def register(patch):
    config = dict(primary=STUDY,after_review=True,patch=patch,hours=HOURS,
        rules="10.04.25 до 19:00. Сигнал 8Ч после 19:00 исполнять со следующего основного утра от 10:00",
        tests=[t.key for t in grid()])
    key = digest(config)
    folder = HOME/key
    (folder/"runs").mkdir(exist_ok=True,parents=True)
    save(folder/"spec.json",encode(config))
    streams = {}
    for period in DATES:
        lo,hi = DATES[period]
        plan = Plan(kind="experiment",code=VERSION,idea=config["rules"]+" · "+period,
                    universe_on="2026-12-29",symbols=list(NAMES),
                    parameters=dict(source=SOURCE,registration=key,holdout=False),
                    periods=[dict(name=period,start=lo,end=hi)],metrics=list(FIELDS),
                    cost_model="Проверка после просмотра. Та же модель БКС и М4")
        cmd=Command(job="pa-hours-"+digest([key,period]),body=plan)
        streams[period]=ledger.submit(BOOK,cmd)["stream"]
    return folder,streams


def run(verify):
    primary = json.loads((HOME/(HOME/"registration").read_text()/"study.json").read_bytes())
    if digest(primary)!=STUDY:
        raise ValueError("Изменилась основная серия")
    inputs = source()
    hourly = pa_hours.prepare(inputs)
    if hourly["key"]!=HOURS:
        raise ValueError("Неверный часовой срез")
    folder, streams = register(repair(hourly,inputs))
    alerts,_ = pa_hours.signals(hourly)
    market = StudyMarket(inputs,alerts)
    results = {}
    with ExitStack() as stack:
        tape = Tape(stack)
        for scenario in ("repair","morning"):
            if scenario=="morning":
                next_morning(market,alerts)
            for t in grid():
                if t.case!=scenario:
                    continue
                stream = streams[t.period]
                try:
                    result,raw = calculate(market,tape,t,{})
                    path = file(folder,t)
                    if not verify:
                        save(path,zlib.compress(raw,level=2))
                    if zlib.decompress(path.read_bytes())!=raw:
                        raise ValueError("Различие в счёте "+t.key)
                    if not verify:
                        attempt(stream,t,result,book=BOOK,code=VERSION,fields=FIELDS)
                except Exception as exc:
                    if not verify:
                        attempt(stream,t,error=str(exc)[:500],book=BOOK,code=VERSION,fields=FIELDS)
                    raise
                old = primary["results"][t.key.rsplit("/",1)[0]+"/base"]
                results[t.key] = dict(result,same=old["daily_proof"]==result["daily_proof"],
                                      delta=round(result["net_pct"]-old["net_pct"],6))
    failed,log = audit(streams,results,BOOK,fields=FIELDS)
    report = dict(results=results,ledger=log,registration=folder.name,admission=False,failed=failed)
    for name,buf in [("hours.csv",csv_bytes(list(results.values()))),("study.json",encode(report))]:
        if not verify:
            save(folder/name,buf)
        if (folder/name).read_bytes()!=buf:
            raise ValueError("Повтор отличается")
    print(folder.name,digest(report),len(results),len(failed),sum(r["same"] for r in results.values()))
    for r in results.values():
        if not r["same"] or r["period"]=="all":
            print(r["key"],r["net_pct"],r["drawdown_pct"],r["early"],r["delta"])


if __name__=="__main__":
    run("--verify" in sys.argv)
