"""Ведомость и выгрузки М6–М8 по зарегистрированным траекториям, без новых сделок."""
from collections import Counter
from decimal import Decimal as D
from hashlib import sha256
import json
import sys

from backtesting.blend import Market
from market_data.snapshots import checksum,digest,encode
from research.blend import load,saved
from research.blend_audit import displacement, explained
from research.blend_extra import grid_extra,read_extra
from research.blend_metrics import annual,attribution,co_losses,contrasts,monthly
from research.blend_plan import (HOME,BOOK,PERIODS,STRESS,MODELS,FILTERS,MODS,Trial,grid,source,ledger,
                                BLOCK,TESTS,DRAWS,SEED,spec)
from research.m1 import csv_bytes,save


def extract(key,t,stats,detail,curves,paths):
    raw=saved(key,t)
    if digest(raw)!=stats["daily_proof"]:
        raise ValueError("Неверный снимок "+t.key)
    extra=t.key.endswith("corr-"+t.mode)
    full=not extra and t.mode not in STRESS
    if full:
        curves[t.key]=raw
        paths[t.key]=[float(r["equity"]) for r in raw]
        paths[t.period]=[r["day"] for r in raw]
    for r in raw:
        d=r["day"]
        for e in r["events"]:
            k=e["kind"]
            item=dict(run=t.key,day=d,symbol=e["symbol"],time=e["time"],kind=k)
            if k in ("buy","sell"):
                detail["fills"].append(dict(**item,**{f:e.get(f) for f in ("source","model","price","quantity",
                    "volume","remaining","amount","fee","friction","reason","pnl")}))
            else:
                more={k:v for k,v in e.items() if k not in ("symbol","time","kind","model","reason","source")}
                detail["orders"].append(dict(**item,model=e.get("model",e.get("owner")),source=e.get("source"),
                    reason=e.get("reason",e.get("action")),details=more))
        detail["daily"].append(dict(run=t.key,**{f:r[f] for f in (
            "day","equity","cash","due","fees","friction","income","shares","owners","attribution","paused")}))
    if full:
        for r in raw:
            r["equity"]=D(r["equity"])
        detail["years"].extend(annual(t.key,raw))


def sensitivity(results):
    for p in ("all","A","B"):
        for model,other in (("pair","average"),("pair","channel"),("pair_mean","pair"),
                            ("pair_strength","pair"),("pair_both","pair"),("pair_both","average_both"),
                            ("filtered","pair"),("filtered","average"),("filtered","channel")):
            for mode in STRESS:
                key=f"{p}/pair/corr-{mode}" if model=="filtered" else f"{p}/{model}/{mode}"
                ref=f"{p}/{other}/{mode}"
                a,b=results[key],results[ref]
                yield dict(period=p,model=model,other=other,mode=mode,run=key,reference=ref,
                           delta=round(a["net_pct"]-b["net_pct"],5),
                           change=round(a["drawdown_pct"]-b["drawdown_pct"],5),
                           dominates=a["net_pct"]>b["net_pct"] and a["drawdown_pct"]<=b["drawdown_pct"])


def coverage(market):
    for d in market.days:
        if d<PERIODS["all"][0]:
            continue
        original=market.f.context[d]
        main=market.primary.get(d,{})
        yield dict(day=d,primary=d in market.main,direction=original["direction"],sigma=original["vol_pct"],
                   reduce=original["reduce"],main_direction=main.get("direction","unknown"),
                   main_sigma=main.get("vol_pct"),main_reduce=main.get("reduce",False),stress=market.f.stress[d])


def build():
    data=load()
    extra=read_extra(data)
    if data["ledger"]!=ledger.audit(BOOK) or set(data["results"])!=set(spec()["trials"]):
        raise ValueError("Изменился журнал")
    market=Market(source())
    results=data["results"]
    results.update(extra["results"])
    tables={k:[] for k in ("orders","fills","daily","years","tests","overlap","missed","value")}
    tables["summary"]=[dict(run=k,**r) for k,r in sorted(results.items())]
    tables["rank"]=list(monthly(market))
    tables["impact"]=list(sensitivity(results))
    tables["index"]=list(coverage(market))
    paths,contexts={},{}
    for p,(lo,hi) in PERIODS.items():
        curves={}
        for t in grid(p):
            extract(data["registration"],t,results[t.key],tables,curves,paths)
        for t in grid_extra():
            if t.period==p:
                extract(extra["registration"],t,results[t.key],tables,curves,paths)
        tables["value"].extend(attribution(p,results))
        tables["overlap"].extend(co_losses(p,curves,market))
        tables["missed"].extend(displacement(p,curves,market))
        if p in ("A","B"):
            tables["tests"].extend(contrasts(p,curves,results))
        period=[r for r in tables["index"] if lo<=r["day"]<=hi]
        contexts[p]={k:sum(x[k]=="unknown" for x in period) for k in ("direction","main_direction")}
        contexts[p].update({k:sum(x[k] for x in period) for k in ("reduce","main_reduce","stress")},days=len(period))
        print(p,len(curves),len(tables["tests"]),flush=True)
    checks=Counter()
    for row in results.values():
        checks.update({k:row[k] for k in ("days","slices","partial","carry","right","gaps","matched")})
    checks["days"]+=len(results)
    if checks["days"]!=len(tables["daily"]) or checks["slices"]!=len(tables["fills"]):
        raise ValueError("Неверный размер выгрузки")
    # Оставляем для экрана полную привязку базовых входов и главных сравнений.
    evidence=list(explained(tables["missed"]))
    data.update(secondary={k:v for k,v in extra.items() if k!="results"},periods=PERIODS,models=MODELS,
                counts=dict(checks),paths=paths,causes=evidence,contexts=contexts,
                breakdown=tables["missed"],stress=list(STRESS),filters=FILTERS,modes=MODS,
                method=dict(draws=DRAWS,tests=TESTS,block=BLOCK,seed=SEED),
                **{k:tables[k] for k in ("rank","years","tests","overlap","value","impact")})
    files={}
    for name,rows in tables.items():
        if not rows:
            raise ValueError(name)
        files[name+".csv"]=csv_bytes(rows)
        rows=None
    data["files"]={k:sha256(blob).hexdigest() for k,blob in files.items()}
    return data,files


def verify_or_store(verify=False):
    data,files=build()
    key=digest(data)
    folder=HOME/key
    if verify:
        if ((HOME/"checked").read_text()!=key or checksum(folder/"report.json")!=key or
            any(checksum(folder/n)!=h for n,h in data["files"].items())):
            raise ValueError("Изменились таблицы")
    else:
        folder.mkdir(exist_ok=True)
        for n,blob in files.items():
            save(folder/n,blob)
        save(folder/"report.json",encode(data))
        save(HOME/"checked",key.encode())
    print(key,data["counts"],len(files))


if __name__=="__main__":
    verify_or_store("--verify" in sys.argv)
