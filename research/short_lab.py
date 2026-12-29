"""Сверка по ленте, сопоставление со старыми прогонами, архив каждой попытки."""
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.pilot_metrics import plain
from backtesting.short_lab import Experiment, Market, cover_time
from market_data.snapshots import digest, encode
from research import short_restart, shorts
from research.m1 import save
from research.short_lab_plan import (BOOK, FIELDS, HOME, PERIODS, SOURCE, VERSION, grid,
                                     ledger, register, spec)
from research.short_plan import Case, attempt, audit, source
from trend_models.pullback import accepts


def path(key, t):
    return HOME/key/"runs"/(t.key.replace("/","_")+".z")


def saved(key, t):
    return json.loads(zlib.decompress(path(key,t).read_bytes()))


def load():
    design = spec()
    key = digest(design)
    study = json.loads((HOME/key/"study.json").read_bytes())
    if (study["registration"] != key or study["ledger"] != ledger.audit(BOOK)
            or study["source"] != SOURCE or study["admission"] is not False
            or set(study["results"]) != set(design["trials"])):
        raise ValueError("Результаты и регистрация разошлись")
    return study


def validate(market, t, days, deals, prior):
    counts = dict(timed=0, delayed=0, overnight=0, control=False)
    if t.name in ("long","mirror") and t.period in PERIODS and t.case == "base":
        old = None
        if t.guard == "lock":
            old = Case(t.period,"pair",t.tariff,t.side,t.leverage)
        elif t.guard in ("wait20","wait60") and t.period == "all":
            old = short_restart.Resume("all","pair",t.tariff,t.side,t.leverage,case=t.guard)
        if old:
            raw = [{k:v for k,v in r.items() if k not in ("stage","factor","resumed")} for r in days]
            if digest(raw) != prior[old.key]["daily_proof"]:
                raise ArithmeticError("Расхождение контроля "+old.key)
            counts["control"] = True
    last_main = next(market.number[r["day"]] for r in reversed(days) if r["day"] in market.number)
    for d in deals:
        if d["model"] != "pullback":
            if t.name != "mirror":
                raise ArithmeticError("Владелец шорта")
            continue
        s = d["symbol"]
        issue = d["source"].split("/")[1]
        if not (issue < d["opened"] and accepts(market.patterns[s, issue], t.name)):
            raise ArithmeticError("Преждевременный вход или неверный фильтр")
        due = market.number[d["opened"]] + t.horizon
        end = market.number[d["closed"]] if d["closed"] else None
        if d["reason"] == "Срок":
            counts["timed"] += 1
            if end < due:
                raise ArithmeticError("Преждевременный выход")
        counts["overnight"] += int(d["closed"] != d["opened"] and d["opened"] < days[-1]["day"])
        counts["delayed"] += int(end > due if end is not None else last_main >= due)
    for row in days:
        for e in row["events"]:
            if e["symbol"] == t.omit or (e["kind"] == "entry" and row["factor"] == "0"):
                raise ArithmeticError("Вход при запрете")
            if e.get("reason") == "Срок" and e["kind"] == "exit":
                if e["side"] != -1 or e["model"] != "pullback":
                    raise ArithmeticError("Срок чужой позиции")
                if e["time"] < cover_time(row["day"]):
                    pos = next(d for d in deals if d["source"] == e["source"])
                    if market.number[row["day"]] <= market.number[pos["opened"]] + t.horizon:
                        raise ArithmeticError("Выкуп до назначенной минуты")
    return counts


def calculate(market, tape, t, prior):
    account = Experiment(market, tape, t)
    curve = [account.tick(*row) for row in market.schedule(t)]
    counts, positions = shorts.verify(market, tape, t, curve)
    stats = shorts.score(t,curve,counts,positions)
    raw = plain(dict(days=curve, deals=positions))
    days, deals = raw["days"], raw["deals"]
    stats.update(validate(market,t,days,deals,prior))
    if D(str(stats["final"])) != (100000 + D(str(stats["long_net"])) + D(str(stats["short_net"]))
                                  - D(str(stats["monthly"]))):
        raise ArithmeticError("Сверка вкладов")
    frozen = None
    for row in reversed(days):
        if row["shares"] or not row["paused"]:
            break
        frozen = row["day"]
    stats.update(guard=t.guard, horizon=t.horizon, frozen=frozen, deal_proof=digest(deals),
                 resumes=account.guard.resumes, halted=account.guard.status=="halt",
                 quarter=sum(d["factor"]=="0.25" for d in days),
                 reduced=sum(d["factor"]=="0.5" for d in days))
    return stats, encode(raw)


def run(repeat=False):
    key, streams = register()
    run_series(key,streams,grid(),BOOK,load,repeat)


def run_series(key,streams,trials,book,reader,repeat):
    prior = {**shorts.load()["results"], **short_restart.get()["results"]}
    market = Market(source())
    results = {}
    patterns = sorted(market.patterns.values(), key=lambda x:(x["day"],x["symbol"]))
    print(key, len(patterns), flush=True)
    with ExitStack() as stack:
        tape = Tape(stack)
        for t in trials:
            stream = streams[t.period,t.tariff,t.guard,t.name]
            try:
                stats, raw = calculate(market,tape,t,prior)
                if not repeat:
                    save(path(key,t), zlib.compress(raw,level=2))
                if zlib.decompress(path(key,t).read_bytes()) != raw:
                    raise ValueError("Расчёт отличается от сохранённого")
                if not repeat:
                    attempt(stream,t,stats,book=book,code=VERSION,fields=FIELDS)
                results[t.key] = stats
            except Exception as exc:
                print(t.key,flush=True)
                if not repeat:
                    attempt(stream,t,error=f"{type(exc).__name__} {exc}"[:1000],book=book,
                            code=VERSION,fields=FIELDS)
                raise
            if len(results)%100 == 0:
                print(len(results),t.key,flush=True)
    failed, log = audit(streams,results,book,fields=FIELDS)
    study = dict(registration=key, source=SOURCE, admission=False, through=PERIODS["all"][1],
                 version=VERSION, results=results, patterns=patterns, ledger=log, failed=failed)
    if repeat:
        if digest(reader()) != digest(study):
            raise ValueError("Не совпал повтор")
    else:
        save(HOME/key/"study.json",encode(study))
    print(key,len(results),log,failed,flush=True)


if __name__=="__main__":
    run("--verify" in sys.argv)
