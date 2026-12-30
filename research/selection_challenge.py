"""Насколько устойчиво исследовательское сочетание баллов и IMOEX."""
from dataclasses import replace
import json
import random
import sys
import zlib

from backtesting.selection import Simulation, account
from market_data.snapshots import digest, encode
from research.adaptive_report import SEED
from research.management_data import inputs
from research.m1 import save
from research.selection_data import HOME, candidates
from research.selection_probe import EXTRA
from research.selection_report import load, STUDY
from research.selection_study import annotate, summarize, WINDOWS
from trend_models.selection import PLANS

PROBE = "ba8fa7352486473f58c41bd2ab1a29374b2def0c18ba0a9bb8b41644e04ae6ef"


def probe():
    p = json.loads((HOME/"probe.json").read_bytes())
    if digest(p)!=PROBE or p["study"]!=STUDY:
        raise ValueError("Другая версия дополнительных исследований")
    return p


def run(verify):
    d = load()
    tests = probe()
    tape = candidates()
    cases = annotate(tape["cases"],d["prior"])
    sim = Simulation(tape["days"],tape["streams"],inputs()["index"])
    detail,curves,dropped,noise = {},{},[],[]
    plan = EXTRA["qualityIndex"][1]
    for p in ("all","C"):
        days = d["dates"][p]
        lo,hi = WINDOWS[p]
        cohort = [c for c in cases if lo<=c["day"] and c["end"]<=hi]
        for x in tests["rows"]:
            if x["test"]!="post" or x["period"]!=p:
                continue
            m,fee = x["method"],x["tariff"]
            a = account(sim,cohort,days,EXTRA[m][1],fee)
            if any(x[k]!=v for k,v in summarize(a).items()):
                raise ValueError("Изменились дополнительные счета")
            key = "/".join((p,fee,"both",m))
            curves[key] = [round(v,2) for v in a["curve"]]
            if m=="qualityIndex":
                detail[key] = {f:a[f] for f in ("ledger","trades","decisions")}
        for s in sorted({q["symbol"] for q in cohort}):
            sub = [q for q in cohort if q["symbol"]!=s]
            a = account(sim,sub,days,plan)
            b = account(sim,sub,days,PLANS["regime"][1])
            dropped.append(dict(period=p,removed=s,quality=a["pct"],control=b["pct"],
                             quality_dd=a["dd"],control_dd=b["dd"],delta=round(a["pct"]-b["pct"],5)))
        rng = random.Random(SEED)
        order = replace(plan,rank="lottery")
        for trial in range(1,251):
            sub = [dict(q,scores=dict(q["scores"],lottery=rng.random())) for q in cohort]
            a = account(sim,sub,days,order)
            noise.append(dict(period=p,trial=trial,n=a["accepted"],pct=a["pct"],dd=a["dd"]))
        print(p,len(dropped),len(noise),flush=True)
    result = dict(probe=PROBE,curves=curves,detail=detail,dropped=dropped,noise=noise)
    path = HOME/"challenge.z"
    body = encode(result)
    if not verify:
        save(path,zlib.compress(body,2))
    if zlib.decompress(path.read_bytes())!=body:
        raise ValueError("Не повторены проверки устойчивости")
    print(digest(result))


if __name__=="__main__":
    run("--verify" in sys.argv)
