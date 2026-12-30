"""H5. Проверенные данные для интерфейса, локальной книги и автономной приёмки."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import zlib

from backtesting.protect import RULES, REF
from market_data.m5_iss import THROUGH
from market_data.snapshots import digest, encode, checksum
from research.fractal_study import source
from research.m1 import save
from research.protect_report import read, PROOFS
from research.protect_study import HOME, PROTOCOL, VERSION, NAMES
from research.target_publish import flat
from web.routers.protect import FILES, RELEASE, load, render

DETAILS = {
    "minute":"77ae8c759931e324af9ec76681667db13e753360371e8af1075534b60e97408f",
    "bridge":"376f28f03bf35d594a807b890a0226c3ff53ececdcd8e6aece39a18f9b58c0ad",
    "wide":"704cad38922bb7894934715552cd8cdf3bda1a1b2607546c04b70ae3de462970",
}
FIELDS = "net_pct drawdown_pct completed profitable open_positions final delta change_dd ci_low ci_high pf".split()


def details(name):
    obj = json.loads(zlib.decompress((HOME/(name+"-details.z")).read_bytes()))
    if digest(obj)!=DETAILS[name] or obj["proof"]!=PROOFS[name] or obj["protocol"]!=PROTOCOL:
        raise ValueError("Данные другого исследования")
    return obj


def position(mode,key,book,tables):
    by_source = {x["source"]:x for x in book}
    if len(by_source)!=len(book):
        raise ValueError("Повтор позиции в счёте")
    for x in book:
        row = {k:v for k,v in x.items() if k not in ("log","fills","parts","after")}
        row.update(firstSL=x["fills"][0]["stop"],lastSL=x["fills"][-1]["stop"])
        tables["positions.csv"].append(dict(mode=mode,**row))
        base = dict(mode=mode,key=key,symbol=x["symbol"],source=x["source"],side=x["side"])
        tables["executions.csv"].extend({**base,**e} for e in x["fills"])
        events = []
        for e in x["log"]:
            kind = e["kind"]
            if kind=="retry":
                child = by_source.get(e["candidate"])
                e.update(filled=bool(child),result=child["net"] if child and child["end"] else None)
                if child and child["parent"]!=x["source"]:
                    raise ValueError("Повтор не связан с выходом")
                dest = "retries.csv"
            else:
                dest = "objectives.csv" if kind in ("plan","target") else "protection.csv"
            tables[dest].append({**base,**e})
            events.append({k:v for k,v in e.items() if k not in ("source","symbol","side")})
        yield dict(row,log=events,fills=x["fills"])


def publish():
    tables = {k:[] for k in FILES}
    tables["direct.csv"] = read("locked")
    results,checks,gates,assets,stats = {},{},{},{},{}
    direct = defaultdict(list)
    for x in tables["direct.csv"]:
        direct[x["tariff"]+"-"+x["model"]].append(float(x["delta"]))
    bars = source()[0]
    daily = {s:[[r["date"],*[r[k] for k in ("open","high","low","close")]] for r in bars[s]
                if r["valid"] and "2017-01-01"<=r["date"]<=THROUGH] for s in NAMES}
    for mode in DETAILS:
        data = details(mode)
        checks[mode] = data["checks"]
        gates[mode] = data["gate"]
        for m,o in data["gate"].items():
            tables["checks.csv"].append(dict(mode=mode,model=m,reference=REF[m],**o))
        for key,x in data["results"].items():
            results[mode+"/"+key] = {k:x[k] for k in FIELDS}
            tables["accounts.csv"].append(dict(mode=mode,**x))
        for key,book in data["books"].items():
            _,fee,rule,*_ = key.split("/")
            name = "-".join([mode,fee,rule])+".json"
            curves = data["curves"][key]
            tables["equity.csv"].extend(dict(mode=mode,key=key,day=d,equity=q) for d,q in curves)
            rows = list(position(mode,key,book,tables))
            stats[mode+"/"+key] = data["stats"][key]
            assets[name] = encode(dict(rows=rows,curve=curves))
        if mode=="wide":
            months = data["months"]
            for month,group in months.items():
                if group["date"][:7]>=month or len(group["weights"])!=30:
                    raise ValueError("Неверная дата состава")
                for symbol,w in group["weights"].items():
                    tables["months.csv"].append(dict(month=month,known=group["date"],symbol=symbol,weight=w))
            for k,before in data["revised"].items():
                tables["payments.csv"].append(dict(key=k,before=before,corrected=data["results"][k]["net_pct"]))
    raw = {name:flat(rows) for name,rows in tables.items()}
    report = dict(version=VERSION,protocol=PROTOCOL,through=THROUGH,admission=False,proofs=DETAILS,
        labels=list(RULES.items()),references=REF,results=results,stats=stats,checks=checks,gates=gates,
        corrected=tables["payments.csv"],months=months,daily=daily,
        direct={k:dict(count=len(v),delta=round(sum(v),2),better=sum(x>0 for x in v),worse=sum(x<0 for x in v))
                for k,v in direct.items()},sizes={k:len(v) for k,v in tables.items()},
        files={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},
        assets={k:hashlib.sha256(v).hexdigest() for k,v in assets.items()})
    root = RELEASE/digest(report)
    root.mkdir(parents=True,exist_ok=True)
    save(root/"report.json",encode(report))
    for name,body in {**assets,**raw}.items():
        save(root/name,body)
    marker = RELEASE/("new-"+root.name)
    save(marker,root.name.encode())
    marker.replace(RELEASE/"published")
    print(root.name,report["sizes"],flush=True)


def offline(outdir):
    report,key = load()
    root = RELEASE/key
    outdir.mkdir(parents=True,exist_ok=True)
    for file,proof in {**report["files"],**report["assets"]}.items():
        if checksum(root/file)!=proof:
            raise ValueError("Изменён файл "+file)
    embedded = {name:json.loads((root/name).read_bytes()) for name in report["assets"]}
    html = render(report,embedded).encode("utf8")
    save(outdir/"Investor_H5.html",html)
    with ZipFile(outdir/"H5_CSV.zip","w",compression=ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(root/name,name)
    with ZipFile(outdir/"H5_CSV.zip") as z:
        if {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=report["files"]:
            raise ValueError("Повреждён архив CSV")
    print(outdir,len(html),len(embedded))


if __name__=="__main__":
    if "--offline" in sys.argv:
        offline(Path(sys.argv[sys.argv.index("--offline")+1]))
    else:
        publish()
