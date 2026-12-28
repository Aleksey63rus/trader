"""Дополнительное сравнение новых счетов на отдельных годах без реинвестирования между ними."""
from contextlib import ExitStack
import json
import sys
import zlib

from backtesting.borrow import Venue,simulate
from backtesting.continuity import Tape
from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT,digest,encode
from research.m1 import save
from research.short_plan import (VERSION,HOME,NAMES,OPTIONS,SOURCE,METRICS,Case,ShortDesign,Register,
                                 attempt,audit,source,spec,ledger)
from research.shorts import verify,score,path

BOOK=ROOT/"data/journals/m678/short_years.sqlite"
DOC=ROOT/"docs/M678_SHORT_YEARS.md"
YEARS={str(y):(max("2017-02-01",f"{y}-01-01"),min("2026-12-26",f"{y}-12-31"))
       for y in range(2017,2027) if y!=2022}


def cases():
    for year in YEARS:
        for name in OPTIONS:
            for tariff in ("investor","trader"):
                yield Case(year,name,tariff)
                for side in ("short","both"):
                    for size in ("rules","capacity"):
                        for lev in (1,2):
                            yield Case(year,name,tariff,side,lev,size)


def design():
    return dict(earlier=digest(spec()),protocol=digest(DOC.read_text(encoding="utf8")),source=SOURCE,
                years=YEARS,after_review=True,trials=[t.key for t in cases()])


def register():
    key=digest(design())
    save(HOME/(key+".json"),encode(design()))
    streams={}
    for year,(lo,hi) in YEARS.items():
        for name in OPTIONS:
            body=ShortDesign(kind="experiment",idea=f"Годовой старт {year} {name}",code=VERSION,
                universe_on="2026-12-28",symbols=list(NAMES),
                parameters=dict(registration=key,after_review=True,source=SOURCE),
                periods=[dict(name=year,start=lo,end=hi)],metrics=list(METRICS),
                cost_model="Модель БКС как у основной серии")
            job="years-"+digest([key,year,name])
            streams[year,name]=ledger.submit(BOOK,Register(job=job,body=body))["stream"]
    return key,streams


def load():
    key=digest(design())
    data=json.loads((HOME/key/"study.json").read_bytes())
    if (data["registration"]!=key or data["ledger"]!=ledger.audit(BOOK)
        or set(data["results"])!=set(design()["trials"])):
        raise ValueError("Изменился протокол годовых стартов")
    return data


def run(repeat=False):
    key,streams=register()
    print(key,len(design()["trials"]),flush=True)
    venue=Venue(source())
    venue.periods=YEARS
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in cases():
            stream=streams[t.period,t.name]
            try:
                curve=simulate(venue,tape,t)
                counts,deals=verify(venue,tape,t,curve)
                stats=score(t,curve,counts,deals)
                raw=encode(plain(dict(days=curve,deals=deals)))
                if not repeat:
                    save(path(key,t),zlib.compress(raw,level=2))
                if zlib.decompress(path(key,t).read_bytes())!=raw:
                    raise ValueError("Снимок изменился")
                if not repeat:
                    attempt(stream,t,stats,book=BOOK)
                results[t.key]=stats
            except Exception as exc:
                print(t.key,flush=True)
                if not repeat:
                    attempt(stream,t,error=f"{type(exc).__name__} {exc}"[:1000],book=BOOK)
                raise
            if len(results)%180==0:
                print(t.period,len(results),flush=True)
    failed,journal=audit(streams,results,BOOK)
    out=dict(registration=key,results=results,ledger=journal,failed=failed)
    if repeat:
        if digest(load())!=digest(out):
            raise ValueError("Не совпала годовая серия")
    else:
        save(HOME/key/"study.json",encode(out))
    print(key,journal,failed)


if __name__=="__main__":
    run("--verify" in sys.argv)
