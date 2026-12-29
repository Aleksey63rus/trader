"""Дополнительная проверка только закрытий IMOEX2 из трёх представлений ISS."""
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.horizon import Venue
from market_data.m5_iss import Archive
from market_data.snapshots import ROOT,digest,encode
from market_data.sources import rows
from research import horizon as core
from research.horizon_data import HOME,load
from research.horizon_extra import PRIMARY,primary
from research.m1 import save
from research.pa_moex import file
from research.short_plan import NAMES,attempt,audit,ledger,source
from trend_models.horizon import rank,regime,strength

BOOK=ROOT/"data/journals/m678/horizon_index.sqlite"
ROUTE="engines/stock/markets/index/boards/SNDX/securities/IMOEX2"
ISSUES=("2025-07-07","2025-07-21","2025-08-25","2025-09-08","2025-11-17","2026-03-02")


def check(archive,day):
    params={"from":day,"till":day}
    def bars(interval):
        return rows(archive.get(ROUTE+"/candles.json",interval=interval,start=0,**params),"candles")
    bar,=bars(24)
    hourly=bars(60)
    official,=rows(archive.get("history/"+ROUTE+".json",**params),"history")
    if (official["SECID"]!="IMOEX2" or official["BOARDID"]!="SNDX" or official["TRADEDATE"]!=day
        or bar["begin"][:10]!=day or [x["begin"] for x in hourly]!=[day+f" {i:02}:00:00" for i in range(7,24)]
        or any(not (0<x["low"]<=min(x["open"],x["close"])<=max(x["open"],x["close"])<=x["high"]) for x in hourly)
        or bar["low"]<=bar["open"]<=bar["high"] or not (
            bar["low"]==min(x["low"] for x in hourly)==official["LOW"] and
            bar["high"]==max(x["high"] for x in hourly)==official["HIGH"] and
            bar["close"]==hourly[-1]["close"]==official["CLOSE"])):
        raise ValueError("Закрытие не подтверждено "+day)
    return dict(day=day,first_hour=hourly[0]["open"],original_open=bar["open"],
                low=bar["low"],high=bar["high"],close=bar["close"],last_hour=hourly[-1]["close"],
                official=official["CLOSE"],proof=digest([bar,hourly,official]))


def recover(data,offline=True):
    archive=Archive(HOME/"iss",offline=offline)
    dates=data["dates"]
    benchmark=data["benchmark"]
    issues=[d for d,v in zip(dates,benchmark,strict=True) if not v and d>="2020-06-22"]
    if tuple(issues)!=ISSUES:
        raise ValueError("Другой набор дефектов IMOEX2")
    details=[check(archive,d) for d in issues]
    for x in details:
        benchmark[dates.index(x["day"])]=x["close"]
    for i,d in enumerate(dates):
        if d<issues[0]:
            continue
        scores={}
        for s,item in data["panel"].get(d,{}).items():
            seg=data["segments"][s]
            if item["member"] and seg[d]<=dates[i-120]:
                closes=[D(str(data["series"][s][x][3])) for x in dates[i-120:i+1]]
                scores[s]=strength(closes,benchmark[i-120:i+1])
        for s,r in rank(scores,regime(benchmark[i-19:i+1])).items():
            old=data["panel"][d][s]
            if old.get("score") is not None and any(old[k]!=v for k,v in r.items()):
                raise ValueError("Изменился исходный полный рейтинг")
            old.update(r)
    return details


def grid():
    return (t for t in core.grid() if t.version in ("rank","regime","ranked","ranked_pa"))


def run(verify,offline):
    _,study=primary()
    data,key=load()
    if key!=core.PANEL_KEY:
        raise ValueError("Другая панель")
    evidence=recover(data,offline)
    cfg=dict(primary=PRIMARY,after_review=True,tests=[x.key for x in grid()],evidence=evidence)
    key=digest(cfg)
    folder=HOME/key
    (folder/"runs").mkdir(parents=True,exist_ok=True)
    save(folder/"registration.json",encode(cfg))
    plan=core.Plan(kind="experiment",code=core.VERSION,idea="Рейтинг с подтверждёнными закрытиями IMOEX2",
        universe_on="2026-12-29",symbols=list(NAMES),parameters=dict(registration=key,holdout=False),
        periods=[dict(name=p,start=a,end=b) for p,(a,b) in core.DATES.items()],metrics=list(core.FIELDS),
        cost_model="Прежние условия М4 и БКС. Изменены только входы с рангом")
    stream=ledger.submit(BOOK,core.Command(job="idx-"+key,body=plan))["stream"]
    market=Venue(source(),{},data,{})
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            try:
                stats,buf=core.calculate(market,tape,t,{})
                if t.period in ("A","2022") and stats["proof"]!=study["results"][t.key]["proof"]:
                    raise ValueError("Изменился прошлый период")
                if not verify:
                    save(file(folder,t),zlib.compress(buf,level=2))
                    attempt(stream,t,stats,book=BOOK,code=core.VERSION,fields=core.FIELDS)
                if zlib.decompress(file(folder,t).read_bytes())!=buf:
                    raise ValueError("Различаются счета")
                results[t.key]=stats
            except Exception as exc:
                if not verify:
                    attempt(stream,t,error=str(exc)[:500],book=BOOK,code=core.VERSION,fields=core.FIELDS)
                raise
    failed,log=audit({key:stream},results,BOOK,fields=core.FIELDS)
    report=dict(results=results,ledger=log,failed=failed,admission=False,registration=key,primary=PRIMARY)
    if not verify:
        save(folder/"study.json",encode(report))
        save(HOME/"index",key.encode())
    if (folder/"study.json").read_bytes()!=encode(report):
        raise ValueError("Не совпали результаты")
    print(key,digest(report),len(results),len(failed))


if __name__=="__main__":
    run("--verify" in sys.argv,"--download" not in sys.argv)
