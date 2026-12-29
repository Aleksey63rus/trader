"""Сборка проверенных таблиц и интерактивной локальной копии H3."""
from collections import defaultdict
from datetime import date, timedelta
import hashlib
import json
import sys
import zlib

import pandas as pd
from analysis.market_periods import aggregate_hours
from backtesting.fractal import RULES
from market_data.m5_iss import THROUGH
from market_data.snapshots import digest, encode
from research import fractal_paper, fractal_report
from research.fractal_study import HOME, VERSION, PROTOCOL, NAMES, inputs, pa_hours, pa_intraday_check, source, save
from research.m1 import csv_bytes
from web.routers.fractals import FILES, RELEASE, render

DETAILS = "4bfdd481e2d5ad4b4928abb905eb045f5a65c17231411e721bc010cca12afde7"
WIDE = "ac78fe507c1e15ee743341f059a4f7c2a724f15ab8f1ecee35f677d106b1dba4"
FIELDS = "source symbol side start end entry exit best best_at mfe move capture net reason quantity".split()


def load(path, key):
    data = json.loads(zlib.decompress((HOME/path).read_bytes()))
    if digest(data)!=key:
        raise ValueError("Отличается архив "+path)
    return data


def examples(logs, data):
    """Для каждого переноса независимо проверяем пять свечей, привязку и строгий край."""
    original = source()
    h = pa_hours.prepare(original)
    pa_intraday_check.repair(h,original)
    output = {}
    by = defaultdict(list)
    for item in logs:
        if "center" in item:
            by[item["symbol"],item["frame"]].append(item)
    for (s,size), items in by.items():
        if size==24:
            rows = [[d+" 00:00",*data["series"][s][d][:4],
                    (date.fromisoformat(d)+timedelta(days=1)).isoformat()+" 00:00"] for d in data["dates"]]
        else:
            raw = pd.DataFrame(h["data"]["symbols"][s]["rows"],columns=["ts",*pa_hours.COLS])
            raw["ts"] = pd.to_datetime(raw.ts)
            grouped = aggregate_hours(raw,size,cutoff=pd.Timestamp("2026-12-27"))
            rows = [[str(r.Index)[:16],r.open,r.high,r.low,r.close,str(r.confirmed_at)[:16]]
                    for r in grouped.itertuples() if not r.shortened]
        idx = {r[0]:i for i,r in enumerate(rows)}
        for item in items:
            i = idx[item["center"]]
            group = rows[i-2:i+3]
            side = item["side"]
            col = 3 if side>0 else 2
            if (len(group)!=5 or group[4][-1]!=item["known"] or group[2][col]!=float(item["level"])
                    or any((r[col]-group[2][col])*side<=0 for j,r in enumerate(group) if j!=2)
                    or item["prior"] and rows[idx[item["prior"]]][col]!=float(item["previous"])):
                raise ValueError("Не подтверждён экстремум "+item["source"])
            name = s+"/"+str(size)+"/"+item["center"]
            output[name] = [row[:5] for row in group]
    return output


def generate():
    detail, wide = load("details.z",DETAILS),load("wide.z",WIDE)
    data = inputs()
    tables = defaultdict(list)
    results = detail["results"]
    for k,x in results.items():
        tables["accounts.csv"].append({**x,**detail["stats"].get(k,{})})
    tables["fixed.csv"] = detail["direct"]
    tables["frames.csv"] = detail["quality"]["frames"]
    tables["changes.csv"] = detail["logs"]
    tables["members.csv"] = [dict(month=m,asof=q["date"],ticker=s,weight=w)
        for m,q in data["months"].items() for s,w in q["weights"].items()]
    tables["hours.csv"] = wide["hours"]
    tables["exceptions.csv"] = wide["issues"]+[dict(symbol=s,day=d,reason="оборот вне OHLC") for s,d in wide["scale"]]
    tables["wide.csv"] = list(wide["results"].values())
    for key,score in wide["results"].items():
        raw = load(wide["root"]+"/"+digest(key)+".z",score["proof"])
        for symbol,d,k in raw["splits"]:
            tables["splits.csv"].append(dict(key=key,symbol=symbol,day=d,ratio=k))
        for name,bucket in (("wide_changes","log"),("notices","notices")):
            tables[name+".csv"].extend(dict(key=key,**q) for q in raw[bucket])
    for group in wide["groups"].values():
        tables["wide_trades.csv"].extend(group["book"])
    selected = {}
    for key,history in detail["records"].items():
        tables["positions.csv"].extend({k:v for k,v in x.items() if k!="parts"} for x in history)
        if key.startswith("all/") and key.endswith("/both/1/base"):
            selected[key] = [[x[k] for k in FIELDS] for x in history]
    if set(tables)!=set(FILES):
        raise ValueError("Проверьте файлы")
    samples = examples(detail["logs"],data)
    sizes = {k:len(v) for k,v in tables.items()}
    for name,rows in tables.items():
        cols = sorted(set().union(*(set(x) for x in rows)))
        tables[name] = csv_bytes([{k:x.get(k) for k in cols} for x in rows])
    report = dict(version=VERSION,protocol=PROTOCOL,primary=fractal_report.PRIMARY,details=DETAILS,wide_proof=WIDE,
        through=THROUGH,admission=False,labels=list(RULES.items()),results=results,stats=detail["stats"],
        wide=wide["results"],passed=detail["gate"],checks=detail["checked"],logs=detail["logs"],samples=samples,
        cols=FIELDS,positions=selected,fixed=detail["direct"],symbols=list(NAMES),paper=fractal_paper.status(),
        sizes=sizes,files={k:hashlib.sha256(v).hexdigest() for k,v in tables.items()})
    return report,tables


def publish():
    report,tables = generate()
    folder = RELEASE/digest(report)
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"report.json",encode(report))
    for name,raw in tables.items():
        save(folder/name,raw)
    marker = RELEASE/("published-"+folder.name)
    save(marker,folder.name.encode())
    marker.replace(RELEASE/"published")
    print(folder.name,report["sizes"],len(report["samples"]),flush=True)
    return folder


def offline(folder):
    report = json.loads((folder/"report.json").read_bytes())
    if digest(report)!=folder.name:
        raise ValueError("Контрольная сумма выпуска")
    html = render(report,offline=True)
    path = folder/digest(html)
    path.mkdir(exist_ok=True)
    save(path/"index.html",html.encode())
    print(path/"index.html")


if __name__=="__main__":
    target = RELEASE/(RELEASE/"published").read_text() if "--offline" in sys.argv else publish()
    if "--tables" not in sys.argv:
        offline(target)
