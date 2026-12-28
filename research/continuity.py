"""Пересчёт без удаления 2022 года. Сверка каждой части, дивидендов и независимого баланса."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import CASH, History, Tape, legacy, simulate
from backtesting.pilot_metrics import metrics, plain
from market_data.m5_terms import conditions
from market_data.snapshots import digest,encode
from research.continuous_plan import HOME, BOOK, DATES, FIELDS, VERSION, ledger, inputs, register, grid, record
from research.m1 import save
from research.m5_seven_protocol import POLICY
from research.m5_seven_publish import minute_lookup, cash_pause
from research.m678 import verify_curve
from risk.sizing import charge, money, price_for


def reconcile(market,tape,t,curve):
    cash,fees,friction,income=CASH,D(0),D(0),D(0)
    amounts=defaultdict(D)
    unpaid={}
    held,marks,counts=Counter(),{},Counter()
    pol=POLICY[t.variant if t.variant in ("cost","strict") else "base"]
    for (d,closes,sess),row in zip(market.schedule(t),curve,strict=True):
        if row["day"]!=d:
            raise ValueError("Не совпадает дата оценки")
        for day in list(amounts):
            if day<=d:
                cash+=amounts.pop(day)
        expected={k:money(held[x.symbol]*x.per_share) for k,x in sess.dividends.items()
                  if held[x.symbol] and t.variant!="price"}
        marks.update(closes)
        used,orders,spent=Counter(),{},Counter()
        for e in row["events"]:
            k,s=e["kind"],e["symbol"]
            if k=="right":
                amount=expected.pop(e["reference"])
                if amount!=e["amount"]:
                    raise ValueError("Не сходится начисление")
                income+=amount
                unpaid[e["reference"]]=amount
            if k=="credit":
                if unpaid.pop(e["reference"])!=e["amount"]:
                    raise ValueError("Неподтверждённое зачисление")
                cash+=e["amount"]
            if k=="order":
                if s in orders or held[s]:
                    raise ValueError("Повтор")
                orders[s]=e
            if k not in ("buy","sell"):
                counts[k]+=1
                continue
            buy=k=="buy"
            stamp=e["time"]
            _,op,hi,lo,v=next(x for x in tape.rows(s,d) if x[0]==stamp)
            lot,tick=conditions(s,d)
            n,price=e["quantity"],e["price"]
            used[s,stamp]+=n
            if (n%lot or n<=0 or used[s,stamp]*100>v*pol.participation_pct or
                    price_for(D(str(op)),tick,pol,buy=buy)!=price or not D(str(lo))<=price<=D(str(hi))):
                raise ArithmeticError("Ошибка объёма или цены "+s+d)
            fee=charge(price,lot,pol)*(n//lot)
            amt=price*n+(fee if buy else -fee)
            if e["amount"]!=amt or e["fee"]!=fee:
                raise ArithmeticError("Ошибка расходов")
            fees+=fee
            friction+=money(abs(price-D(str(op)))*n)
            counts["slices"]+=1
            if buy:
                spent[s]+=n
                if (not "10:01"<=stamp<="10:15" or price>orders[s]["limit"]
                        or spent[s]>orders[s]["quantity"] or e["remaining"]!=orders[s]["quantity"]-spent[s]):
                    raise ArithmeticError("Неверное поручение на покупку")
                counts["buys"]+=held[s]==0
                held[s]+=n
                cash-=amt
            else:
                held[s]-=n
                if held[s]<0 or held[s]!=e["remaining"]:
                    raise ArithmeticError("Неверный остаток")
                if not held[s]:
                    del held[s]
                amounts[market.settled[d]]+=amt
            counts["partial"]+=e["remaining"]>0
        due=sum(amounts.values(),D(0))+sum(unpaid.values(),D(0))
        equity=cash+due+sum(money(marks[s]*n) for s,n in held.items())
        if (expected or cash<0 or (cash,due,fees,friction,income,dict(held),equity)!=
                (row["cash"],row["due"],row["fees"],row["friction"],row["income"],row["shares"],row["equity"])):
            raise ArithmeticError("Независимый баланс "+t.key+d)
    return counts


def one(market,tape,trial,lookup):
    curve,owners=simulate(market,tape,trial)
    counts=Counter()
    if trial.variant=="legacy":
        check=verify_curve(market,legacy(trial),curve,owners,lookup)
        counts.update(slices=check["fills"],beyond=check["beyond"],impossible=check["impossible"],
                      right=check["rights"])
    else:
        counts=reconcile(market,tape,trial,curve)
    stats=metrics(curve,CASH)
    if trial.variant!="legacy":
        stats["buys"]=counts["buys"]
    if stats["closed"]+stats["open"]!=stats["buys"]:
        raise ValueError("Незавершённые позиции")
    stats.update(income=float(curve[-1]["income"]),days=len(curve)-1,**cash_pause(curve),
                 **{k:counts[k] for k in ("slices","beyond","impossible","partial","carry","cancel","resume","right")})
    stats["first"]=curve[1]["day"]
    stats["last"]=curve[-1]["day"]
    stats["resumed_on"]=[r["day"] for r in curve if any(e["kind"]=="resume" for e in r["events"])]
    return curve,stats


def path(key,t):
    return HOME/key/"runs"/(t.key.replace("/","_")+".z")


def saved(key,t):
    return json.loads(zlib.decompress(path(key,t).read_bytes()))


def run(verify=False):
    source,check,fingerprint=inputs()
    key,streams=register(fingerprint)
    market=History(source)
    results={}
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tape=Tape(stack)
        lookup=minute_lookup(stack)
        for p in DATES:
            for t in grid(p):
                try:
                    curve,stats=one(market,tape,t,lookup)
                    results[t.key]=stats
                    if not verify:
                        save(path(key,t),zlib.compress(encode(plain(curve)),level=3))
                        record(streams[p],t,stats)
                    if digest(saved(key,t))!=stats["daily_proof"]:
                        raise ValueError("Изменена история "+t.key)
                except Exception as exc:
                    print(t.key,flush=True)
                    if not verify:
                        record(streams[p],t,error=f"{type(exc).__name__} {exc}"[:1500])
                    raise
            print(p,len(results),flush=True)
    attempts=[e["body"] for stream in streams.values() for e in ledger.history(BOOK,stream)["events"][1:]]
    done=[v for v in attempts if v["status"]=="finished"]
    if len(done)!=len(results) or {v["parameters"]["trial"] for v in done}!=set(results):
        raise ValueError("Нет регистрации результатов")
    for e in done:
        if {k:results[e["parameters"]["trial"]][k] for k in FIELDS}!=e["metrics"]:
            raise ValueError("Не совпал журнал")
    report=dict(version=VERSION,registration=key,source=fingerprint,through="2026-12-26",admission=False,
                results=results,ledger=ledger.audit(BOOK),failed=[x["note"] for x in attempts if x["status"]=="failed"],
                payouts=source[2],comparison=check)
    out=HOME/key/"study.json"
    if verify:
        if digest(json.loads(out.read_bytes()))!=digest(report):
            raise ValueError("Расчёт изменился")
    else:
        save(out,encode(report))
    print(key,report["ledger"],report["failed"])


if __name__=="__main__":
    run("--verify" in sys.argv)
