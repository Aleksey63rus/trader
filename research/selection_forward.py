"""H7. Заранее зарегистрированные виртуальные счета на неизменяемых снимках H6."""
from datetime import date, datetime, timedelta
import json
import sys

from backtesting.selection import account, Simulation
from market_data.snapshots import ROOT, digest, encode, now
from research import management_forward as h6
from research.exit_wide import SECTOR
from research.m1 import save
from research.selection_data import PROTOCOL, check
from risk.shorts import allowed
from trend_models.selection import LIVE, PLANS, Plan, history, score

FOLDER = ROOT/"data/journals/m678/selection_paper"
MODELS = {k:PLANS[k][1] for k in LIVE}
MODELS["qualityIndex"] = Plan("quality","regime")


def rules():
    names = ("trend_models/selection.py","backtesting/selection.py","research/selection_forward.py",
             "market_data/continuity.py","risk/shorts.py","backtesting/continuity.py","risk/sizing.py",
             "research/exit_wide.py","market_data/m5_terms.py")
    return digest([h6.rules(),*[(ROOT/k).read_text(encoding="utf8") for k in names]])


def enable(folder=FOLDER):
    check()
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"active.json").exists():
        from research.selection_report import load
        prior = load()["prior"]
        parent,records = h6.journal()
        t = now()
        last = (t.date()-timedelta(days=int(t.hour<18))).isoformat()
        plan = dict(source=digest(parent),protocol=PROTOCOL,rules=rules(),models=list(MODELS),
                    version=1,capital=100000,tariff="investor",created=t.isoformat(),
                    after=max([last,parent["after"],*[r["day"] for r in records]]),
                    m5=parent["m5"],symbols=parent["symbols"],training=digest(prior))
        save(folder/"history.json",encode(prior))
        save(folder/"active.json",encode(dict(plan=plan,proof=digest(plan))))
    return journal(folder)[0]


def journal(folder=FOLDER):
    check()
    entry = json.loads((folder/"active.json").read_bytes())
    plan = entry["plan"]
    training = json.loads((folder/"history.json").read_bytes())
    parent = digest(plan)
    source,records = h6.journal()
    if (parent!=entry["proof"] or plan["version"]!=1 or plan["models"]!=list(MODELS)
            or plan["training"]!=digest(training) or plan["source"]!=digest(source)
            or plan["protocol"]!=PROTOCOL or plan["rules"]!=rules() or plan["capital"]!=100000
            or plan["tariff"]!="investor" or plan["symbols"]!=source["symbols"] or plan["m5"]!=source["m5"]):
        raise ValueError("Изменена регистрация H7")
    checked = []
    for i,file in enumerate(sorted(folder.glob("????-??-??.json"))):
        r = json.loads(file.read_bytes())
        if (i>=len(records) or file.stem!=r["day"] or records[i]["day"]!=r["day"] or
                r["source"]!=records[i]["proof"] or r["parent"]!=parent or set(r["accounts"])!=set(MODELS)
                or r["proof"]!=digest({k:v for k,v in r.items() if k!="proof"})):
            raise ValueError("Нарушена последовательность H7")
        parent = r["proof"]
        checked.append(r)
    return plan,checked,training,records


def ranked(signals,prior):
    return [dict(c,sector=SECTOR.get(c["symbol"],"other"),
                 scores=score(c["x"],c["owner"],history(prior,c["day"][:4]))) for c in signals]


def advance(days,streams,signals,index):
    orders,expired = [],[]
    for start,d in zip(days,days[1:]):
        for c in signals.get(start,[]):
            if (c["day"]!=start or (date.fromisoformat(d)-date.fromisoformat(start)).days!=1
                    or c["side"]<0 and not allowed(d,"11:00")):
                if d==days[-1]:
                    expired.append(c["id"])
                continue
            orders.append(dict(c,start=d))
    sim = Simulation(days,streams,index,ongoing=True)
    results = {}
    for name,plan in MODELS.items():
        a = account(sim,orders,days,plan)
        live = []
        for p in a["active"]:
            c,t = p["order"],p["result"]
            live.append(dict(id=c["id"],qty=t["remaining"],entry=c["px"],side=c["side"],
                             stop=t["last"],net=t["net"],pending=t["pending"]))
        results[name] = dict(nav=a["nav"],dd=a["dd"],accepted=a["accepted"],closed=a["closed"],
            day=a["ledger"][-1] if days else None,positions=live,expired=expired,
            decisions=[t for t in a["decisions"] if t["day"]==days[-1]],
            exits=[t for t in a["trades"] if t["exit"][:10]==days[-1]])
    return results


def collect(folder=FOLDER):
    plan,old,training,records = journal(folder)
    if not records:
        return status(folder)
    parent,raw = h6.h2.journal()
    if ([r["source"] for r in records]!=[r["proof"] for r in raw] or parent["m5"]!=plan["m5"]):
        raise ValueError("H6 должен быть обновлён после H2")
    samples = h6.h3.snapshots(plan,raw)
    index = h6.inputs()["index"]
    index.update({r["day"]:r["imoex"] for r in records if r["imoex"]})
    days,streams,signals = h6.tape(raw,samples,index)
    issued = {}
    proof = digest(plan)
    for i,record in enumerate(records):
        d = record["day"]
        stamp = datetime.fromisoformat(old[i]["stamp"]) if i<len(old) else now()
        state = h6.h3.classify(plan,record,stamp)
        if state=="timely":
            if digest(signals.get(d,[]))!=digest(record["signals"]):
                raise ValueError("Изменение сигнала H6 "+d)
            issued[d] = ranked(record["signals"],training)
        if i<len(old)-1:
            if state!=old[i]["status"] or digest(issued.get(d,[]))!=digest(old[i]["signals"]):
                raise ValueError("Изменение статуса или сигнала H7")
            proof = old[i]["proof"]
            continue
        values = advance([day for day in days if day<=d],streams,issued,index)
        if i>=len(old):
            stamp = now()
            if h6.h3.classify(plan,record,stamp)!=state:
                raise ValueError("Истёк срок наблюдения")
        row = dict(day=d,source=record["proof"],parent=proof,stamp=stamp.isoformat(),
                   status=state,signals=issued.get(d,[]),accounts=values)
        row["proof"] = proof = digest(row)
        save(folder/(d+".json"),encode(row))
    return status(folder)


def status(folder=FOLDER):
    if not (folder/"active.json").exists():
        return dict(enabled=False)
    plan,rows,_,source = journal(folder)
    return dict(enabled=True,created=plan["created"],after=plan["after"],symbols=plan["symbols"],
        through=rows[-1]["day"] if rows else None,backlog=len(source)-len(rows),
        signals=sum(len(r["signals"]) for r in rows),timely=sum(r["status"]=="timely" for r in rows),
        late=sum(r["status"]=="late" for r in rows),accounts=rows[-1]["accounts"] if rows else {},
        proof=rows[-1]["proof"] if rows else digest(plan))


if __name__=="__main__":
    if "--enable" in sys.argv:
        enable()
    result = collect() if "--collect" in sys.argv else status()
    print({k:v for k,v in result.items() if k!="accounts"})
