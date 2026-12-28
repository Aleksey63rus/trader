"""Зафиксированный опыт М6–М8. Независимый контроль денег, количества и исходных минут."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date
from decimal import Decimal as D
from itertools import combinations
import json
import sys
import zlib

from backtesting.multi import CASH, Market, simulate, policy
from backtesting.pilot_metrics import metrics, paired, plain
from market_data.m5_terms import conditions, THROUGH
from market_data.moex_hours import CHANGES, hours
from market_data.snapshots import digest, encode
from research.m1 import save
from research.m5_seven_publish import minute_lookup, cash_pause
from research.m678_data import HOME, read, calendar
from research.m678_plan import BOOK, RANGES, VERSION, grid, register, record, ledger
from risk.sizing import capacity, charge, money
from trend_models.alternatives import overlap


def verify_curve(market,trial,curve,owners,lookup):
    cash, income, fees, friction = CASH,D(0),D(0),D(0)
    marks, held, who = {},Counter(),{}
    earnings, owed = defaultdict(D),defaultdict(D)
    costs, count = policy(trial),Counter()
    no_idea = 0
    last = curve[-1]["day"]
    for (d,prices,session),row in zip(market.schedule(trial),curve,strict=True):
        if row["day"]!=d:
            raise ValueError("Нарушен порядок переоценки")
        cash += owed.pop(d,D(0))
        marks.update(prices)
        expected = {key:money(held[item.symbol]*item.per_share) for key,item in session.dividends.items()
                    if held[item.symbol]}
        used = Counter()
        if d!=last:
            no_idea += not any(e["kind"]=="target" and "enter" in e["models"].values() for e in row["events"])
        for e in row["events"]:
            kind,s = e["kind"],e["symbol"]
            if kind=="right":
                amount = expected.pop(e["reference"])
                if amount!=e["amount"]:
                    raise ValueError("Ошибка права")
                earnings[who[s]] += amount
                income += amount
                count["rights"] += 1
                continue
            if kind=="allocation":
                count["conflicts"] += int(e["plan_result"]["conflict"])
                count["clipped"] += int(bool(e["plan_result"]["limits"]))
            if kind not in ("buy","sell"):
                continue
            stamp, qty, price = e["time"],e["quantity"],e["price"]
            lot,tick = conditions(s,d)
            q = (market.nine[s,d] if stamp<"10:00" else session.bars[s])
            h = hours(d,primary=session.main,morning="morning_closed" not in market.rows[s][d]["events"])
            if not h or not h.contains(stamp) or qty<=0 or qty%lot or price%tick:
                raise ValueError(f"Неверное исполнение {trial.key} {d} {stamp}")
            op,low,volume = lookup(s,d+" "+stamp+":00")
            buy = kind=="buy"
            offset = (costs.half_spread+costs.slippage)*tick
            basis = price+(-offset if buy else offset)
            protection = e["reason"] in ("Защита","Разрыв через защиту")
            if not (low<=basis<=op if protection else basis==op and stamp==session.opens.strftime("%H:%M")):
                raise ValueError("Цена не подтверждается исходной минутой")
            used[s] += qty
            if used[s]>capacity(q,costs):
                raise ValueError(f"Превышение планового объёма {d} {s}")
            fee = charge(price,lot,costs)*(qty//lot)
            amount = money(price*qty)+(fee if buy else -fee)
            if amount!=e["amount"] or fee!=e["fee"]:
                raise ValueError("Расхождение с тарифом")
            fees += fee
            friction += money(offset*qty)
            count["fills"] += 1
            count["beyond"] += qty*10>volume
            count["impossible"] += qty>volume
            count["stops"] += protection or e["reason"]=="Открытие через защиту"
            count["gaps"] += e["reason"] in ("Разрыв через защиту","Открытие через защиту")
            if buy:
                if s in who:
                    raise ValueError("Повторный вход")
                if trial.model!="hold":
                    issued = e["source"].split("/")[1]
                    model = owners[e["source"]]
                    if ((date.fromisoformat(d)-date.fromisoformat(issued)).days!=1 or
                            market.state(trial,s,issued)[model]!="enter" or op<=e["stop"]):
                        raise ValueError("Нет действующего решения")
                else:
                    model = "hold"
                who[s] = model
                cash -= amount
                held[s] += qty
                earnings[model] -= amount
            else:
                model = who[s]
                held[s] -= qty
                if held[s]==0:
                    del held[s],who[s]
                owed[market.settled[d]] += amount
                earnings[model] += amount
            e.update(model=model,volume=int(volume),above=qty*10>volume,impossible=qty>volume)
        net = earnings.copy()
        for s,n in held.items():
            net[who[s]] += money(marks[s]*n)
        due = sum(owed.values(),D(0))+income
        balance = cash+due+sum(money(marks[s]*n) for s,n in held.items())
        if (expected or cash<0 or any(n<=0 for n in held.values()) or balance!=CASH+sum(net.values()) or
                (cash,due,income,fees,friction,dict(held),balance)!=
                (row["cash"],row["due"],row["income"],row["fees"],row["friction"],row["shares"],row["equity"])):
            raise ValueError(f"Проверка баланса {trial.key} {d}")
        row["attribution"] = dict(net)
    return {**{k:count[k] for k in ("fills","beyond","impossible","rights","stops","gaps","clipped","conflicts")},
            "without_entry":no_idea,"days":len(curve)-1,"by_model":{k:float(v) for k,v in net.items()}}


def trial_path(key,t):
    return HOME/key/"runs"/(t.key.replace("/","_")+".json.z")


def saved(key,t):
    return json.loads(zlib.decompress(trial_path(key,t).read_bytes()))


def one(market,t,stream,key,lookup,verify):
    curve,owners = simulate(market,t)
    audit = verify_curve(market,t,curve,owners,lookup)
    stats = dict(**metrics(curve,CASH),**audit,**cash_pause(curve),income=float(curve[-1]["income"]))
    if stats["buys"]!=stats["closed"]+stats["open"]:
        raise ValueError("Не совпало число позиций")
    if verify:
        if digest(saved(key,t))!=stats["daily_proof"]:
            raise ValueError("Дневные записи изменились")
    else:
        save(trial_path(key,t),zlib.compress(encode(plain(curve)),level=3))
        record(stream,t,stats)
    return stats,curve

def run(verify=False):
    inputs = read()
    key,streams = register(inputs[-1])
    lab = Market(inputs)
    path = HOME/key
    (path/"runs").mkdir(parents=True,exist_ok=True)
    stats, graphs, shared = {},{},[]
    long_curves = {}
    with ExitStack() as stack:
        lookup = minute_lookup(stack)
        for p,stream in streams.items():
            part = {}
            for t in grid(p):
                try:
                    score,curve = one(lab,t,stream,key,lookup,verify)
                except Exception as exc:
                    if not verify:
                        record(stream,t,None,f"{type(exc).__name__} {exc}",book=BOOK)
                    raise
                part[t.key] = curve
                stats[t.key] = dict(score,reference=t.reference)
                if p in ("A","B","shift"):
                    graphs[t.key] = [dict(day=r["day"],equity=float(r["equity"])) for r in curve]
                    if p!="shift":
                        long_curves[t.key] = [dict(day=r["day"],equity=r["equity"]) for r in curve]
            singles = ["average","momentum","channel","mean","strength"]
            for x,y in combinations(singles,2):
                shared.append(dict(period=p,x=x,y=y,**overlap(part[f"{p}/{x}/base"],part[f"{p}/{y}/base"],lab.f.stress)))
            print(p,len(stats),flush=True)
    histories = [ledger.history(BOOK,stream)["events"] for stream in streams.values()]
    attempts = [e["body"] for events in histories for e in events if e["kind"]=="attempt"]
    finished = [e for e in attempts if e["status"]=="finished"]
    if len(finished)!=len(stats) or {e["parameters"]["cell"] for e in finished}!=set(stats):
        raise ValueError("Неполный журнал М2")
    for e in finished:
        row = stats[e["parameters"]["cell"]]
        if not all(row[k]==v for k,v in e["metrics"].items()):
            raise ValueError("Итог отличается от М2")
    tests = 445+len(attempts)
    for name,score in stats.items():
        ref = score["reference"]
        score["delta"] = round(score["net_pct"]-stats[ref]["net_pct"],6)
        score["dd_delta"] = round(score["drawdown_pct"]-stats[ref]["drawdown_pct"],6)
        score["valid"] = not score["impossible"] and not stats[ref]["impossible"]
        if name in long_curves and name!=ref:
            score["paired"] = paired(long_curves[name],long_curves[ref],tests)
    hours_log, totals = calendar(inputs[0],inputs[3]["tapes"])
    selected = [dict(period=p,**r) for p in ("A","B") for r in lab.f.selection(*RANGES[p])]
    contexts = [v for d,v in lab.f.context.items() if any(a<=d<=b for a,b in (RANGES["A"],RANGES["B"]))]
    report = dict(version=VERSION,registration=key,source=inputs[-1],through=THROUGH,admission=False,
                  ledger=ledger.audit(BOOK),attempts=len(attempts),tests=tests,
                  failed=[x["note"] for x in attempts if x["status"]!="finished"],
                  results=stats,graphs=graphs,pairs=shared,selection=selected,context=contexts,
                  hours=totals,changes=CHANGES,te=inputs[3]["context"]["captured"],ranges=RANGES)
    if verify:
        if digest(json.loads((path/"study-v2.json").read_bytes()))!=digest(report):
            raise ValueError("Нарушена воспроизводимость")
    else:
        save(path/"study-v2.json",encode(report))
    print(key,report["ledger"],report["failed"])
    return report,hours_log


if __name__=="__main__":
    run("--verify" in sys.argv)
