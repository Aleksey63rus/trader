"""М6–М8. Повтор, сверка М5 и независимая проверка ограничений каждого счёта."""
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.blend import CASH, Market, run_trial
from backtesting.continuity import Tape
from backtesting.pilot_metrics import metrics, plain
from market_data.snapshots import digest,encode
from research.blend_plan import (HOME, PERIODS, VERSION, SOURCE, spec, source,
                                 register, record, group, grid, audit)
from research.continuity import reconcile, saved as original
from research.continuous_plan import Trial as Previous
from research.m1 import save

PREVIOUS = "fe6bb025f0edadbc8eaac1c009bdb2a8681b2e6d5b09f4d4bd6306afb45f0079"
CHECKS = {**{m:m for m in ("average","channel","momentum","strength","mean","hold","cash")},
          "average_both":"mix"}


def match(t,curve):
    if t.period not in ("all","2022") or t.model not in CHECKS:
        return False
    if t.mode=="regime" and t.model=="average_both":
        name = "context"
    elif t.mode=="base":
        name = CHECKS[t.model]
    else:
        return False
    old = original(PREVIOUS,Previous(t.period,name,"legacy" if name=="cash" else "volume"))
    for x,y in zip(curve,old,strict=True):
        if x["day"]!=y["day"] or x["shares"]!=y["shares"] or any(
            x[k]!=D(y[k]) for k in ("equity","cash","due","fees","friction","income","realized","unrealized")):
            raise ArithmeticError(f"Баланс М5 не совпал {t.key} {x['day']}")
    return True


def review(t,curve):
    stats=Counter()
    filters=Counter()
    events=Counter()
    passive=t.model in ("cash","hold")
    for i,r in enumerate(curve):
        day_orders = set()
        if set(r["owners"])!=set(r["shares"]) or set(r["shares"])-set(t.names):
            raise ValueError("Состав позиций")
        if not passive and len(r["owners"])>3:
            raise ValueError("Превышен лимит числа позиций")
        if CASH+sum(r["attribution"].values())!=r["equity"]:
            raise ArithmeticError("Вклад не сходится")
        fresh=False
        for e in r["events"]:
            kind=e["kind"]
            if kind=="vote":
                fresh |= bool(e["entries"])
                stats["conflicts"] += e["conflict"]
                stats["agreed"] += len(e["entries"])>=2
                stats["already"] += bool(e["entries"]) and e["action"] in ("sell","keep")
                stats["unconfirmed"] += e["action"]=="confirm"
            elif kind=="budget":
                if e["symbol"] in day_orders or e["lots"]>e["requested"]:
                    raise ValueError("Повтор цели")
                day_orders.add(e["symbol"])
                if e["caps"] and e["lots"]!=min(e["caps"].values()):
                    raise ValueError("Размер превышает предел")
                stats["reduced"] += 0<e["lots"]<e["requested"]
                if e["lots"]==0:
                    filters[e["reason"]]+=1
                if e.get("rule") and e["factor"]<1:
                    stats["modified"]+=1
                    stats["binding"]+=bool(e["caps"]) and e["caps"][e["rule"]]<min(
                        n for name,n in e["caps"].items() if name!=e["rule"])
            elif kind=="order" and not passive and e["symbol"] not in day_orders:
                raise ValueError("У поручения нет цели")
            elif kind=="sell":
                if e["reason"]=="Защита" and e["remaining"]==0:
                    stats["protected"]+=1
            events[kind]+=1
        if i:
            stats["no_entry"] += not fresh
            stats["flat_paused"] += not passive and r["paused"] and not r["shares"]
    start = None
    if not passive:
        for r in reversed(curve[1:]):
            if not r["paused"] or r["shares"]:
                break
            start=r["day"]
    result={k:stats[k] for k in ("conflicts","agreed","already","unconfirmed","modified","binding",
                                "protected","reduced","flat_paused","no_entry")}
    return dict(**result,filters=dict(filters),pause_blocks=filters["Пауза"],frozen=start,
                first_pause=next((r["day"] for r in curve if r["paused"] and not passive),None),
                gaps=events["gap"],requests=events["order"],income=float(curve[-1]["income"]),
                contribution={m:float(x) for m,x in curve[-1]["attribution"].items()})


def path(key, t):
    return HOME/key/"runs"/(t.key.replace("/","_")+".z")


def saved(key,t):
    return json.loads(zlib.decompress(path(key,t).read_bytes()))


def one(market,tape,t):
    curve=run_trial(market,tape,t)
    counts=reconcile(market,tape,t,curve)
    out=metrics(curve,CASH)
    out.update(review(t,curve),matched=match(t,curve),days=len(curve)-1,
               first=curve[1]["day"],last=curve[-1]["day"],
               **{k:counts[k] for k in ("buys","slices","partial","carry","right","cancel")})
    if out["buys"]!=out["open"]+out["closed"]:
        raise ValueError("Число покупок")
    return curve,out


def load():
    key=digest(spec())
    raw=json.loads((HOME/key/"study.json").read_bytes())
    if raw["registration"]!=key or raw["source"]!=SOURCE or raw["admission"] is not False:
        raise ValueError("Нет исходной регистрации")
    return raw


def run(verify=False):
    raw=source()
    key,streams=register()
    market=Market(raw)
    results={}
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tape=Tape(stack)
        for p in PERIODS:
            for t in grid(p):
                stream=streams[group(t)]
                try:
                    curve,out=one(market,tape,t)
                    if not verify:
                        save(path(key,t),zlib.compress(encode(plain(curve)),level=3))
                    if digest(saved(key,t))!=out["daily_proof"]:
                        raise ValueError("Не совпал дневной отпечаток")
                    if not verify:
                        record(stream,t,out)
                    results[t.key]=out
                except Exception as exc:
                    print(t.key,flush=True)
                    if not verify:
                        record(stream,t,error=f"{type(exc).__name__} {exc}"[:1050])
                    raise
                if len(results)%25==0:
                    print(len(results),t.key,flush=True)
    failed,journal=audit(streams,results)
    data=dict(version=VERSION,source=SOURCE,registration=key,results=results,failed=failed,ledger=journal,
              admission=False,through=PERIODS["all"][1],maps=raw[3]["context"]["captured"])
    if verify:
        if digest(load())!=digest(data):
            raise ValueError("Результат повторного расчёта отличается")
    else:
        save(HOME/key/"study.json",encode(data))
    print(key,len(results),sum(x["matched"] for x in results.values()),journal,failed)


if __name__=="__main__":
    run("--verify" in sys.argv)
