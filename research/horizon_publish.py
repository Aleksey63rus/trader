"""Проверка результатов H1 и выпуск неизменяемых таблиц, заданий и отчёта."""
from collections import defaultdict
import hashlib
import json
import sys
import zlib

from backtesting.horizon import LABELS
from market_data.snapshots import digest,encode
from research import horizon_extra, horizon_study, horizon_index
from research.horizon import NAMES,grid,PANEL_KEY
from research.horizon_data import HOME,PROTOCOL,SOURCE,THROUGH,VERSION,load
from research.m1 import csv_bytes,save
from research.pa_moex import DATES,file
from research.pa_moex_publish import interval,trades,sensitivity
from web.routers.horizon import FILES,render,HOME as RELEASE

EXTRA="592c1520e4839ff7d04812086dbd84630f2ca7ed322a44d05bd477a4203f4032"
CHECK="8532bd878354c524c53b3a50b114eb0b6c8d29789e75bacbfa2ad181a5099cce"


def finance(data,outputs):
    folder,main=horizon_extra.primary()
    checked=HOME/(HOME/"index").read_text()
    revised=json.loads((checked/"study.json").read_bytes())
    if digest(revised)!=CHECK or set(revised["results"])!={x.key for x in horizon_index.grid()}:
        raise ValueError("Не подтверждены результаты по индексу")
    extra_folder=HOME/(HOME/"addon").read_text()
    addon=json.loads((extra_folder/"study.json").read_bytes())
    if digest(addon)!=EXTRA or main["failed"] or addon["failed"]:
        raise ValueError("Неподтверждённые расчёты")
    results,extra,refs,dates,curves={},{},{},{},{}
    for jobs,root,group,target in [(grid(),folder,main,results),
                                   (horizon_extra.grid(),extra_folder,addon,extra)]:
        for t in jobs:
            original=group["results"][t.key]
            updated=t.key in revised["results"]
            row=revised["results"][t.key] if updated else original
            if updated:
                outputs["initial.csv"].append(dict(original,revised_pct=row["net_pct"],
                    change=round(row["net_pct"]-original["net_pct"],6)))
            raw=json.loads(zlib.decompress(file(checked if updated else root,t).read_bytes()))
            if digest(raw)!=row["proof"]:
                raise ValueError(t.key)
            days=raw["days"]
            calendar=[d["day"] for d in days]
            if dates.setdefault(t.period,calendar)!=calendar:
                raise ValueError("Различаются даты")
            curve=[float(x["equity"]) for x in days]
            positions=trades(t.key,days,{s:data["series"][s][calendar[-1]][3] for s in NAMES})
            if len(positions)!=row["buys"]+row["opened"]:
                raise ValueError("Не совпало число позиций")
            stats=sensitivity(positions,row)
            if target is results:
                if t.version in ("turn","base"):
                    refs[t.key]=curve
                ref=main["results"][row["reference"]]
                band=interval(curve,refs[row["reference"]])
                stats.update(delta=round(row["net_pct"]-ref["net_pct"],6),
                    dd_delta=round(row["drawdown_pct"]-ref["drawdown_pct"],6),
                    ci_low=band["low"],ci_high=band["high"])
            target[t.key]=dict(row,**stats)
            if t.case=="base":
                curves[t.key]=[*curve[:-1:5],curve[-1]]
                outputs["daily.csv"].extend(dict(key=t.key,day=d["day"],equity=d["equity"],
                    long_net=d["long_net"],short_net=d["short_net"],monthly=d["monthly"]) for d in days)
                outputs["trades.csv"].extend(positions)
                outputs["timing.csv"].extend(dict(key=t.key,**x) for x in raw["checks"])
    outputs["summary.csv"]=list(results.values())
    outputs["extra.csv"]=list(extra.values())
    primary=[x for x in results.values() if x["model"]=="chain" and x["side"]=="both"
              and (x["period"] in ("A","B") or x["scenario"].startswith("no-"))]
    if len(primary)!=18 or sum(x["control"] for x in results.values())!=42:
        raise ValueError("Не все контроли")
    passed=all(x["delta"]>0 and (x["period"]=="all" or x["ci_low"]>0 and x["dd_delta"]<=0) for x in primary)
    return dict(results=results,extra=extra,curves=curves,passed=passed,primary=horizon_extra.PRIMARY,
                addon=EXTRA,dates=DATES,timeline={k:[*v[:-1:5],v[-1]] for k,v in dates.items()})


def build():
    data,key=load()
    if key!=PANEL_KEY:
        raise ValueError("Изменилась панель")
    outputs=defaultdict(list)
    outputs["close.csv"]=horizon_index.recover(data)
    stats,events,ratings,missing,spread=horizon_study.compare(data)
    cards=horizon_study.deck(data)
    if len(cards)!=120 or len({x["id"] for x in cards})!=len(cards):
        raise ValueError("Не совпали задания")
    matrix=defaultdict(list)
    for item in ratings:
        matrix[item["day"]].append([item[k] for k in ("place","symbol","score","rank","regime","close")])
    for values in matrix.values():
        values.sort()
    for month,c in data["months"].items():
        outputs["universe.csv"].extend(dict(month=month,as_of=c["date"],total=c["total"],symbol=s,weight=w)
                                       for s,w in c["weights"].items())
    outputs.update({"study.csv":stats,"signals.csv":events,"ratings.csv":ratings,"spread.csv":spread,
                    "coverage.csv":data["info"],"missing.csv":missing})
    info={k:sum(x[k] for x in data["info"]) for k in ("rows","member","eligible","missing","warmup","thin")}
    if len(missing)+info["eligible"]!=info["member"]:
        raise ValueError("Расхождение в числе наблюдений")
    accounts=finance(data,outputs)
    if set(outputs)!=set(FILES):
        raise ValueError("Изменились таблицы")
    tables={name:csv_bytes(values) for name,values in outputs.items()}
    report=dict(version=VERSION,through=THROUGH,protocol=PROTOCOL,source=SOURCE,panel=key,admission=False,revision=CHECK,
        labels=list(LABELS.items()),info=info,coverage=data["info"],matrix=matrix,stats=stats,months=data["months"],
        spread=horizon_study.describe([x["diff"] for x in spread]),cards=len(cards),deck=digest(cards),
        files={name:hashlib.sha256(content).hexdigest() for name,content in tables.items()},
        sizes={name:len(values) for name,values in outputs.items()},**accounts)
    return report,tables,cards


def offline(folder):
    report=json.loads((folder/"report.json").read_bytes())
    if digest(report)!=folder.name:
        raise ValueError("Выпуск повреждён")
    html=render(report,offline=True)
    page=folder/digest(html)
    page.mkdir(exist_ok=True)
    save(page/"index.html",html.encode())
    print(page/"index.html")


def publish():
    report,tables,cards=build()
    key=digest(report)
    folder=RELEASE/key
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/"report.json",encode(report))
    save(folder/"cards.json",encode(cards))
    for name,content in tables.items():
        save(folder/name,content)
    print(key,report["sizes"],flush=True)
    save(RELEASE/"published",key.encode())
    return folder


if __name__=="__main__":
    folder=RELEASE/(RELEASE/"published").read_text() if "--offline" in sys.argv else publish()
    if "--tables" not in sys.argv:
        offline(folder)
