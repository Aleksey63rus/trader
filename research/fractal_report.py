"""H3. Сверка моментов переноса, итогов позиций и прямого эффекта выхода."""
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.fractal import FRAME, PAIR, EXTRA
from backtesting.pilot_metrics import plain
from market_data.snapshots import digest, encode
from research.exit_fixed import stop_at_one
from research.exit_moves import Minutes, summary
from research.fractal_study import HOME, grid, config, prepare, file, save
from research.pa_moex_publish import interval, trades, sensitivity
from risk.sizing import grid as on_tick

PRIMARY = "131ba4cf4d800cef8e81ba56777f8b9d572046fd33dfc3126bbed1a394b32bde"


def read():
    root = HOME/digest(config())
    report = json.loads((root/"study.json").read_bytes())
    if (digest(report)!=PRIMARY or report["failed"] or report["registration"]!=root.name or
            digest(json.loads((root/"registration.json").read_bytes()))!=root.name):
        raise ValueError("Неверный архив H3")
    return root, report


def check(v, t, raw):
    entries, seen = {}, {}
    for day in raw["days"]:
        for e in day["events"]:
            if e["kind"]=="entry":
                entries[e["source"]] = day["day"]+" "+e["time"],e["side"],D(e["stop"])
    total = 0
    for row in raw["log"]:
        src = row["source"]
        stamp, side, start = entries[src]
        if row["kind"]=="turn":
            continue
        applied = row["day"]+" "+row["time"]
        if applied<=stamp or (D(row["stop"])-seen.get(src,start))*side<=0:
            raise ValueError("Нарушен порядок или расширена защита "+src)
        seen[src] = D(row["stop"])
        if "frame" not in row:
            continue
        if not stamp<row["known"]<=applied or row["center"]>=row["known"]:
            raise ValueError("Недоступный фрактал "+src)
        levels = v.levels[row["symbol"],FRAME[t.version]][row["day"],side]
        bar, = [p for tag,p in levels if p.known==row["known"] and tag<=row["time"]]
        edges = [bar.level]
        if t.version in PAIR:
            if not bar.prior_time or not bar.prior_time<bar.center:
                raise ValueError("Пара экстремумов")
            edges.append(bar.previous)
        tick = D(row["tick"])
        wanted = (min if side>0 else max)(edges)-side*tick
        if on_tick(wanted,tick,up=side<0)!=D(row["stop"]) or t.version=="fib" and not bar.zone:
            raise ValueError("Неверная цена")
        total += 1
    return total


def fixed(v, tape, t, history, raw):
    groups = defaultdict(list)
    for d in raw["days"]:
        for e in d["events"]:
            if e["kind"] in ("entry","exit","borrow","dividend"):
                groups[e["source"]].append((d["day"]+" "+e["time"], e))
    out = []
    main = sorted(v.main)
    for rule in EXTRA[1:]:
        for position in history:
            levels = v.levels.get((position["symbol"],FRAME.get(rule)))
            row = stop_at_one(tape,main,position,groups[position["source"]],t.tariff,levels=levels,
                              stepped=rule=="steps",even=rule not in ("four","eight"))
            out.append(dict(model=rule,**row))
    return out


def build():
    root, report = read()
    v, quality = prepare()
    results = report["results"]
    records, curves, base, stats, timeline = {}, {}, {}, {}, {}
    direct, logs = [], []
    checked = 0
    with ExitStack() as stack:
        tape = Tape(stack)
        moves = Minutes(tape,v.main)
        for t in grid():
            key = t.key
            stat = results[key]
            raw = json.loads(zlib.decompress(file(root,t).read_bytes()))
            if digest(raw)!=stat["proof"]:
                raise ValueError(key)
            checked += check(v,t,raw)
            days = raw["days"]
            dates = [r["day"] for r in days]
            curve = [float(r["equity"]) for r in days]
            if t.version=="add":
                base[key] = curve
            ref = stat["reference"]
            band = interval(curve,base[ref])
            stat.update(delta=round(stat["net_pct"]-results[ref]["net_pct"],6),
                        change_dd=round(stat["drawdown_pct"]-results[ref]["drawdown_pct"],6),
                        ci_low=band["low"],ci_high=band["high"])
            if t.case!="base":
                continue
            timeline[t.period] = [*dates[:-1:5],dates[-1]]
            curves[key] = [*curve[:-1:5],curve[-1]]
            book = trades(key,days,{s:r[dates[-1]]["close"] for s,r in v.rows.items() if dates[-1] in r})
            stat.update(sensitivity(book,stat))
            history = moves.all(book,days)
            if len(history)!=stat["completed"]:
                raise ValueError("Позиции не сошлись")
            records[key] = history
            stats[key] = summary(history)
            if t.period=="all" and t.side=="both":
                logs.extend(dict(key=key,**x) for x in raw["log"])
                if t.version=="add":
                    direct.extend(fixed(v,tape,t,history,raw))
                print(key,flush=True)
    gate = {}
    for rule in EXTRA[1:]:
        group = [x for x in results.values() if x["model"]==rule and x["side"]=="both" and
                 (x["period"] in ("A","B") or x["scenario"].startswith("no-"))]
        gate[rule] = len(group)==18 and all(x["delta"]>0 and (x["period"]=="all" or
                                 x["ci_low"]>0 and x["change_dd"]<=0) for x in group)
    return plain(dict(results=results,stats=stats,records=records,curves=curves,timeline=timeline,
                      logs=logs,direct=direct,gate=gate,checked=checked,quality=quality))


if __name__ == "__main__":
    obj = build()
    path = HOME/"details.z"
    if "--verify" not in sys.argv:
        save(path,zlib.compress(encode(obj),level=2))
    if digest(json.loads(zlib.decompress(path.read_bytes())))!=digest(obj):
        raise ValueError("Повтор расходится")
    print("OK",obj["checked"],obj["gate"],digest(obj))
