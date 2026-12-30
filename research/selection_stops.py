"""Дополнение к H7 по вопросу о выборе первого стопа отдельно для каждой стратегии."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from research.adaptive_report import load, LIBRARY, paired, holm
from research.m1 import csv_bytes, save
from research.selection_data import HOME, check
from trend_models.selection import OWNERS

STOPS = ("pct","atr","edge")


def report():
    check()
    groups = defaultdict(list)
    rows = []
    for c in load()["cases"]:
        if c["day"]<"2024-01-01":
            continue
        r = dict(id=c["id"],day=c["day"],entry=c["start"],symbol=c["symbol"],
                 owner=c["owner"],side=c["side"],price=c["px"],qty=c["quantity"])
        for stop in STOPS:
            # Единственная меняемая часть — начальный SL. Перенос и TP выключены.
            t = c["outcomes"][LIBRARY.index((stop,"base"))]
            r[stop] = 100*t["net"]/(c["px"]*c["quantity"])
            r.update({stop+"_"+k:t[k] for k in ("sl","net","reason","exit","r")})
        rows.append(r)
        groups[c["owner"],c["side"]].append(r)
    if len(rows)!=592 or len(groups)!=5:
        raise ValueError("Изменились общие входы")
    groups["all",0] = rows
    checks = []
    for (owner,side),items in groups.items():
        changes = np.array([[x[k]-x["pct"] for k in STOPS[1:]] for x in items])
        stats,_,quarters = paired(items,changes)
        for code,t in zip(STOPS[1:],stats,strict=True):
            checks.append(dict(owner=OWNERS.get(owner,"Все"),side=side,n=len(items),quarters=quarters,
                stop=code,base=fmean(r["pct"] for r in items),mean=fmean(r[code] for r in items),
                **{k:v for k,v in t.items() if k!="holm"}))
    for row,p in zip(checks,holm(np.array([q["p"] for q in checks])),strict=True):
        row["holm"] = round(float(p),7)
    return rows,checks


if __name__=="__main__":
    rows,checks = report()
    HOME.mkdir(parents=True,exist_ok=True)
    save(HOME/"initial_trades.csv",csv_bytes(rows))
    save(HOME/"initial_checks.csv",csv_bytes(checks))
    if len(sys.argv)>1:
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/"H7_Initial_stops.zip"
        files = ["initial_trades.csv","initial_checks.csv"]
        if not path.exists():
            with ZipFile(path,"x",compression=ZIP_DEFLATED) as z:
                for name in files:
                    z.write(HOME/name,name)
        with ZipFile(path) as z:
            if z.testzip() or any(z.read(k)!=(HOME/k).read_bytes() for k in files):
                raise ValueError("Проверка приложения о стопах не пройдена")
    for r in checks:
        print(r["owner"],r["side"],r["stop"],r["n"],*(round(r[k],4) for k in
            ("base","mean","delta","lo","hi","holm")))
