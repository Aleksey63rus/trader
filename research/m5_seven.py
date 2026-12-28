"""Воспроизведение финансовой части М5 и независимый пересчёт денежных потоков."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal as D, ROUND_CEILING, ROUND_HALF_UP
import json
import zlib

from backtesting.m5_seven import Dataset, simulate
from backtesting.pilot_metrics import metrics, paired, plain
from market_data.m5_terms import SCALE, conditions
from market_data.snapshots import digest, encode
from research.m1 import save
from research.m5_seven_protocol import (BOOK, CAPITAL, HOME, LONG, PERIODS, POLICY, STATS, STRATEGIES,
                                          grid, ledger, record, register, source_data)


def cents(x):
    return x.quantize(D("0.01"),rounding=ROUND_HALF_UP)


def audit(market, run, curve):
    """Из сделок и количества накануне независимо сверяются деньги, права и стоимость."""
    amounts, shares, marks = defaultdict(D), Counter(), {}
    cash, fees, income = D(CAPITAL),D(0),D(0)
    counts = Counter()
    policy = POLICY[run.profile]
    for (day,closes,sess),row in zip(market.schedule(run),curve,strict=True):
        if day != row["day"]:
            raise ValueError("Пропущена переоценка")
        before = shares.copy()
        cash += amounts.pop(day, D(0))
        expected = {key:cents(shares[x.symbol]*x.per_share) for key,x in sess.dividends.items() if shares[x.symbol]}
        income += sum(expected.values())
        used = Counter()
        for e in row["events"]:
            s, kind = e["symbol"],e["kind"]
            if kind == "right":
                if expected.pop(e["reference"]) != e["amount"]:
                    raise ArithmeticError("Неверное право на выплату")
                counts["rights"] += 1
                continue
            if kind not in ("buy","sell"):
                continue
            buy = kind=="buy"
            price,qty,tag = e["price"],e["quantity"],e["time"]
            lot,tick = conditions(s,day)
            used[s] += qty
            planned = int(sess.bars[s].available*policy.participation_pct/100)//lot*lot
            if qty<=0 or qty%lot or price%tick or used[s]>planned:
                raise ArithmeticError(f"Нарушены условия торгов {run.key} {day} {s}")
            tape = market.rows[s][day]["tape"]
            limit = None
            if tag in tape["openings"]:
                reference, actual = tape["openings"][tag]
                limit = D(reference)/SCALE
            if e["reason"] in ("Разрыв через защиту","Защита"):
                records = market.late[s][day] if run.profile=="late" and tag>="10:15" else tape["lows"]
                matched = next(x for x in records if x[0]==tag)
                actual = matched[3]
                limit = price+(policy.half_spread+policy.slippage)*tick
                if not D(matched[2])/SCALE <= limit <= D(matched[1])/SCALE:
                    raise ArithmeticError("Факт касания уровня не подтверждён")
                counts["stops"] += 1
            if limit is None or price != limit+(1 if buy else -1)*(policy.half_spread+policy.slippage)*tick:
                raise ArithmeticError("Расхождение с минутой исполнения")
            if buy and run.strategy!="hold":
                issued = date.fromisoformat(e["source"].split("/")[1])
                if (date.fromisoformat(day)-issued != timedelta(days=1) or limit<=e["stop"]
                        or market.state(run,s,issued.isoformat())!="enter"):
                    raise ArithmeticError("Вход не подтверждён сигналом")
            fee = (price*lot*policy.commission_pct/100+policy.fixed_per_lot).quantize(D(".01"),rounding=ROUND_CEILING)
            fee *= qty//lot
            if e["fee"] != fee:
                raise ArithmeticError("Ошибка тарифа")
            fees += fee
            if buy:
                cash -= price*qty+fee
                shares[s] += qty
            else:
                amounts[market.settled[day]] += price*qty-fee
                shares[s] -= qty
                if not shares[s]:
                    del shares[s]
            counts["fills"] += 1
            counts["beyond"] += qty*10 > actual
            counts["over_volume"] += qty > actual
            e["actual_volume"] = actual
            e["daily_cap"] = planned
            e["exceeds_tenth"] = qty*10 > actual
        if expected:
            raise ArithmeticError("Не отражено право на выплату")
        if sess.main:
            for s in set(shares) | set(before):
                counts["held_days"] += 1
                counts["sparse"] += market.rows[s][day]["minutes"]!=520
        marks.update(closes)
        due = sum(amounts.values()) + income
        balance = cash + due + sum(cents(marks[s]*n) for s,n in shares.items())
        if (cash<0 or any(n<0 for n in shares.values()) or
                (cash,due,fees,income,dict(shares),balance) !=
                (row["cash"],row["due"],row["fees"],row["income"],row["shares"],row["equity"])):
            raise ArithmeticError(f"Не сходится независимый баланс {run.key} {day}")
    return {k:counts[k] for k in ("rights","stops","fills","beyond","over_volume","held_days","sparse")}


def score(market,run,curve):
    stats = audit(market,run,curve)
    result = metrics(curve,D(CAPITAL))
    for k in ("first_period","second_period"):
        result.pop(k)
    result.update(**stats, income=float(curve[-1]["income"]),days=len(curve)-1,
                  start=curve[0]["day"], first=curve[1]["day"],last=curve[-1]["day"],
                  paused=sum(row["paused"] for row in curve))
    return result


def file_for(proof,run):
    return HOME / "runs" / proof / (run.key.replace("/","_")+".json.z")


def saved_curve(proof,run):
    return json.loads(zlib.decompress(file_for(proof,run).read_bytes()))


def calculate(verify_only=False):
    source, main, dividends, terms, fingerprint = source_data()
    proof, streams = register(fingerprint)
    market = Dataset(source,main,dividends)
    results, main_curves = {}, {}
    for label in PERIODS:
        stream = streams[label]
        finished = {e["body"]["parameters"]["cell"]:e["body"]["metrics"]
                    for e in ledger.history(BOOK,stream)["events"]
                    if e["kind"]=="attempt" and e["body"]["status"]=="finished"}
        for run in grid(label):
            path = file_for(proof,run)
            try:
                curve = simulate(market,run)
                summary = score(market,run,curve)
                if run.key in finished or verify_only:
                    if finished[run.key]!={k:summary[k] for k in STATS} or digest(saved_curve(proof,run))!=summary["daily_proof"]:
                        raise ArithmeticError("Результат расходится с журналом или ведомостью")
                else:
                    path.parent.mkdir(exist_ok=True,parents=True)
                    save(path,zlib.compress(encode(plain(curve)),level=3))
                    record(stream,run,summary)
                results[run.key] = summary
                if run.group=="all" and run.profile=="base" and label in LONG:
                    main_curves[run.key] = [dict(day=x["day"],equity=x["equity"]) for x in curve]
            except Exception as exc:
                if not verify_only:
                    record(stream,run,error=f"{type(exc).__name__} {exc}"[:1500])
                raise
        print(label,len(results),flush=True)
    histories = [ledger.history(BOOK,s)["events"] for s in streams.values()]
    trials = [e for h in histories for e in h if e["kind"]=="attempt"]
    tests = 144+sum(e["body"]["parameters"]["cell"].split("/")[-1] in STRATEGIES for e in trials)
    for p in PERIODS:
        for run in grid(p):
            x = results[run.key]
            hold = results[run.comparison]
            x.update(hold=hold["net_pct"],hold_dd=hold["drawdown_pct"],delta=round(x["net_pct"]-hold["net_pct"],6))
            if run.key in main_curves and run.strategy in STRATEGIES:
                x["paired"] = paired(main_curves[run.key],main_curves[run.comparison],tests)
    output = dict(protocol=proof, source=fingerprint, results=results, ledger=ledger.audit(BOOK),
                  attempts=len(trials),tests=tests, balances=sum(x["days"]+1 for x in results.values()),
                  first_saved=min(h[0]["saved_at"] for h in histories),last_saved=max(h[-1]["saved_at"] for h in histories),
                  protected=digest(market.depth), admission=False, curves=plain(main_curves))
    save(HOME / ("results-"+proof+".json"),encode(output))
    print(proof,output["ledger"],output["balances"],flush=True)


if __name__=="__main__":
    import sys
    calculate("--verify" in sys.argv)
