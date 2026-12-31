"""H10. Повторение отбора по всем подмножествам исходной очереди H9."""
from itertools import combinations
import json
import sys
import zlib

from backtesting.adapt import MAIN,MODELS,queue
from backtesting.structure import account,batch
from market_data.snapshots import ROOT,digest,encode
from research.adapt_data import prepare,snapshot
from research.adapt_study import HOME as H9,WINDOWS,load_choice,audit,extended
from research.m1 import save
from research.rotation_config import HOME,PROTOCOL

BASE = "988779ccbfef8302334aa9c14e61f90f46c498a6d25fec9dfa057f0771719ba3"
NAMES = {"M":"Средние","K":"Канал","P":"Price Action","S":"Отбой вниз","F":"Ложный пробой"}
CODES = {"average":"M","channel":"K","pa_turn":"P","pullback":"S","sweep":"F"}
CORE = "MKPS"
FEES = ("investor","trader")


def inputs():
    if digest((ROOT/"docs/ROTATION_PROTOCOL.md").read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Изменены условия H10")
    cards = {q["id"]:q for q in load_choice()["cards"]}
    b,m,items = prepare()
    for c in items:
        q = cards[c["id"]]
        if snapshot(c)!={k:v for k,v in q.items() if k not in ("fixed","rolling")}:
            raise ValueError(c["id"])
        c["decision"] = q
    return b,m,items


def prior():
    data = json.loads(zlib.decompress((H9/"portfolios.z").read_bytes()))
    if digest(data)!=BASE:
        raise ValueError("Архив H9")
    return data["accounts"]


def store(name,data,verify):
    HOME.mkdir(parents=True,exist_ok=True)
    path = HOME/(name+".z")
    raw = encode(dict(data,protocol=PROTOCOL,base=BASE))
    if not verify:
        save(path,zlib.compress(raw,4))
    if zlib.decompress(path.read_bytes())!=raw:
        raise ValueError("Изменился результат "+name)
    print(digest(json.loads(raw)),len(raw),flush=True)


def subsets():
    return ["".join(t) for size in range(1,5) for t in combinations(CORE,size)]


def pick(rows):
    """Функция принимает только разработочную часть выборки."""
    options = []
    for code in subsets():
        pair = [rows[t,code] for t in FEES]
        if min(a["n"] for a in pair)>=50:
            options.append((min(a["pct"]-a["dd"] for a in pair),-len(code),code))
    return max(options)[2]


def run(verify=False):
    ref = prior()
    b,m,items = inputs()
    windows = {"AB":[d for d in b["dates"]["all"] if d<"2024-01-01"],**b["dates"]}
    summary,chosen,curves,confirmed = {},{},{},[]
    for version in ("H7","H9"):
        plan,planner = (MAIN,queue) if version=="H9" else (MODELS["control"][1],batch)
        train = {}
        for p,days in windows.items():
            pool = [c for c in items if days[0]<=c["day"] and c["end"]<=days[-1]]
            for t in FEES:
                for code in subsets()+(["F",CORE+"F"] if version=="H9" else []):
                    records = [c for c in pool if CODES[c["owner"]] in code]
                    key = "/".join((version,p,t,code))
                    a = account(m,records,days,plan,t,True,planner=planner)
                    audit(key,a)
                    result = extended(a)
                    summary[key] = result
                    if p=="AB":
                        train[t,code] = result
                    if p in ("C","all"):
                        curves[key] = a["curve"]
                    if p in WINDOWS and code in (CORE,CORE+"F","F"):
                        base = "control" if version=="H7" else {CORE:"main","F":"sweep",CORE+"F":"blend"}[code]
                        if result!=ref["/".join((p,t,"both",base))]:
                            raise ValueError("Контроль "+key)
                        confirmed.append(key)
                m.memo.clear()
            if p=="AB":
                chosen[version] = pick(train)
            print(version,p,len(summary),flush=True)
    store("mix",dict(accounts=summary,chosen=chosen,curves=curves,verified=confirmed),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
