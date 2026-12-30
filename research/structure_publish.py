"""H8. Контроль исходных данных, парный анализ и проверяемый выпуск для приёмки."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import fmean,median
import sys
import zlib
from zipfile import ZipFile, ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import encode, digest, checksum
from research.exit_data import inputs
from research.m1 import save, csv_bytes
from research.structure_data import HOME, FEATURES, PROTOCOL, check
from research.structure_study import benchmark, WINDOWS
from research.target_publish import flat
from trend_models.structure import LABELS, RULES, MODELS
from web.routers.structure import FILES, RELEASE, edition, render

STUDY = "b010e4ce9bf226b722df80af15b2f14998a64945770080bb904ebbc1bfed264f"
BREAKOUT = "763a4d5e57647858566d7121fdce985f3a38ac9344e78d2482c8558165cb990b"


def validate(d,b,br):
    check()
    if (digest(d)!=STUDY or d["features"]!=FEATURES or d["protocol"]!=PROTOCOL or d["bench"]!=b["proof"]
            or digest(br)!=BREAKOUT or br["through"]!=b["dates"]["all"][-1] or br["admission"] is not False):
        raise ValueError("Другая версия расчёта")
    for data in (d,b):
        for key,a in data["accounts"].items():
            nav = data["curves"][key]
            if len(nav)!=len(b["dates"][key.split("/")[0]]) or nav[-1]!=a["nav"]:
                raise ValueError("Даты или капитал "+key)
    for key,p in d["detail"].items():
        if len(p["trades"])!=d["accounts"][key]["n"]:
            raise ValueError("Неполные сделки "+key)
        for r in p["trades"]:
            if not (r["signal"]<r["entry"][:10] and r["exit"]>=r["entry"]
                    and (r["price"]-r["sl"])*r["side"]>0 and r["risk"]<=r["idea"]+.001
                    and (r["last"]-r["sl"])*r["side"]>=0):
                raise ValueError("Стоп "+r["id"])
    if any(e["known"][:10]>e["active"] for e in br["stops"]):
        raise ValueError("Фрактал из будущего")
    if any(e["known"]>e["active"] for e in br["intraday"]):
        raise ValueError("Часовой фрактал из будущего")


def grouped(pairs):
    out = []
    for period,(lo,hi) in WINDOWS.items():
        for owner in LABELS:
            r = [q for q in pairs if q["owner"]==owner and lo<=q["day"] and q["end"]<=hi]
            if r:
                out.append(dict(period=period,owner=owner,n=len(r),
                    up=sum(q["diff"]>0 for q in r),down=sum(q["diff"]<0 for q in r),
                    old=fmean(q["old_net"]*100/q["price"]/q["qty"] for q in r),
                    new=fmean(q["new_net"]*100/q["price"]/q["qty"] for q in r),
                    oldSL=sum(q["old_reason"]=="SL" for q in r),newSL=sum(q["new_reason"]=="SL" for q in r)))
    return out


def sensitivity(br):
    # Одна строка — одна сделка. Проверка влияния каждого года на среднюю разницу.
    for r in br["summary"]:
        g = [q for q in br["trades"] if q["complete"] and r["frame"]==q["frame"]
             and r["side"] in (0,q["side"]) and r["subset"] in ("all","wave" if q["wave"] else "other")
             and WINDOWS[r["period"]][0]<=q["day"]<=WINDOWS[r["period"]][1]]
        if len(g)!=r["paired"]:
            raise ValueError("Выборка выходов")
        if g:
            for h in ("h4","h8"):
                r[h+"_pct"] = fmean(q[h+"_pct"] for q in g)
                r[h+"_r"] = fmean(q[h+"_r"] for q in g)
                r[h+"_median"] = median(q[h+"_pct"] for q in g)
                r[h+"_worst"] = min(q[h+"_pct"] for q in g)
            years = sorted({q["day"][:4] for q in g})
            sub = [fmean(q["pct"]-q["pct_result"] for q in g if q["day"][:4]!=y)
                   for y in years] if len(years)>1 else []
            r.update(median=median(q["pct"] for q in g),median4=median(q["pct_result"] for q in g),
                     worst=min(q["pct"] for q in g),worst4=min(q["pct_result"] for q in g),
                     without_min=min(sub,default=None),without_max=max(sub,default=None))


def gazp(example):
    data = inputs()
    series = data["series"]["GAZP"]
    if series["2026-08-24"][1:4]!=[83.99,81.53,83.09]:
        raise ValueError("Изменился день GAZP")
    primary = set(data["dates"])
    out = []
    for d,(op,high,low,close,volume,_) in sorted(series.items()):
        if not "2026-07-13"<=d<=data["dates"][-1]:
            continue
        row = dict(day=d,open=op,high=high,low=low,close=close,volume=volume,primary=d in primary)
        for key,name in (("daily_follow","manual"),("weekly_follow","manual"),("raw_daily","daily"),
                         ("raw_weekly","daily"),("manual_h4","manual"),("manual_h8","manual"),
                         ("raw_h4","daily"),("raw_h8","daily")):
            trade,track = example[name],example[key]
            active = trade["entry"][:10]<=d<=(track.get("exit") or "9999")[:10]
            steps = [t for t in track["stops"] if t["active"][:10]<=d]
            row[key] = (steps[-1]["level"] if steps else trade["sl"]) if active else None
        out.append(row)
    return out


def publish():
    d = json.loads(zlib.decompress((HOME/"study_v3.z").read_bytes()))
    br = json.loads((HOME/"breakout_v3.json").read_bytes())
    b = benchmark()
    validate(d,b,br)
    sensitivity(br)
    chart = gazp(br["example"])
    tables = {
        "accounts.csv":[dict(account=k,**a) for k,a in d["accounts"].items()],
        "baseline.csv":[dict(account=k,**a) for k,a in d["reference"].items()],
        "signals.csv":d["signals"],"groups.csv":d["groups"],"pairs.csv":d["pairs"],
        "corrections.csv":d["rights"],"bench.csv":[dict(account=k,**a) for k,a in b["accounts"].items()],
        "hold.csv":b["trades"],"payout.csv":b["rights"],"breakout.csv":br["trades"],
        "stops.csv":[dict(frame=t["id"].split("/")[1],**t) for t in br["stops"]]+br["intraday"],
        "comparison.csv":br["summary"],"gazp.csv":chart,
        "equity.csv":[dict(account=key,day=day,nav=v) for source in (d,b)
                for key,values in source["curves"].items()
                for day,v in zip(b["dates"][key.split("/")[0]],values)]
    }
    for key,file in (("trades","positions"),("changes","levels"),("ledger","ledger"),("decisions","decisions")):
        tables[file+".csv"] = [dict(account=k,**r) for k,v in d["detail"].items() for r in v[key]]
    if set(tables)!=set(FILES):
        raise ValueError("Неверный набор таблиц")
    result = dict(version="structure-1",through=THROUGH,admission=False,study=STUDY,breakout=BREAKOUT,
        protocol=PROTOCOL,source=b["proof"],features=FEATURES,
        results=[dict(key=k,title=t,**asdict(config)) for k,(t,config) in MODELS.items()],
        dates=b["dates"],owners=LABELS,rules=RULES,accounts=d["accounts"],curves=d["curves"],reasons=d["reasons"],
        bench=b["accounts"],benchmarks=b["labels"],passive=b["curves"],missing=b["missing"],
        example=br["example"],candles=chart,comparison=br["summary"],signals=br["trades"],stops=br["stops"],
        intraday=br["intraday"],
        groups=grouped(d["pairs"]),pairs=d["pairs"],excluded=d["excluded"],
        positions={k.split("/")[-1]:p["trades"] for k,p in d["detail"].items() if k.startswith("C/investor/both/")},
        sizes={k:len(v) for k,v in tables.items()})
    raw = {k:(flat(rows) if k in ("signals.csv","breakout.csv","comparison.csv") else csv_bytes(rows))
           for k,rows in tables.items()}
    result["files"] = {k:hashlib.sha256(b).hexdigest() for k,b in raw.items()}
    key = digest(result)
    target = RELEASE/key
    target.mkdir(parents=True,exist_ok=True)
    for name,body in raw.items():
        save(target/name,body)
    save(target/"report.json",encode(result))
    marker = RELEASE/("new-"+key)
    save(marker,key.encode("ascii"))
    marker.replace(RELEASE/"published")
    if edition()[1]!=key:
        raise ValueError("Не удалось воспроизвести выпуск")
    print(key,result["sizes"])


def export(folder):
    data,key = edition()
    folder.mkdir(parents=True,exist_ok=True)
    html = render(data,True)
    save(folder/"Investor_H8.html",html.encode("utf8"))
    path = folder/"H8_CSV.zip"
    with ZipFile(path,"w",compression=ZIP_DEFLATED) as z:
        for name in FILES:
            src = RELEASE/key/name
            if checksum(src)!=data["files"][name]:
                raise ValueError("Изменена таблица "+name)
            z.write(src,name)
    with ZipFile(path) as z:
        if z.testzip() or {name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}!=data["files"]:
            raise ValueError("Не совпал архив")
    print(key,len(html))


if __name__=="__main__":
    if len(sys.argv)==1:
        publish()
    else:
        export(Path(sys.argv[1]))
