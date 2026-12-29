"""Зафиксированная до расчёта сетка H3 и воспроизводимый журнал счетов."""
from contextlib import ExitStack
from datetime import date, timedelta
from functools import lru_cache
import json
import sys
from typing import Literal
import zlib

import pandas as pd

from analysis.market_periods import aggregate_hours
from backtesting.continuity import Tape
from backtesting.fractal import RULES, EXTRA, Structural
from backtesting.pa_moex import Test
from market_data.moex_hours import hours
from market_data.snapshots import ROOT, digest, encode
from research import exit_report, exit_study, pa_hours, pa_intraday_check
from research.exit_data import NAMES, PANEL_KEY, inputs
from research.fractal_data import HOME
from research.m1 import save
from research.pa_moex import DATES, FEES, HOURS, STRESS, file
from research.short_plan import (SOURCE, StudyExperiment, StudyPlan, attempt, audit, ledger, source)
from trend_models.fractal_stop import turns, organize, structure
from trend_models.pa_levels import match
from trend_models.price_action import candles

PROTOCOL = "250d27a71ec3072afab6ab1d2b46cab5345c8c96b40691116d4c924ad78e96de"
DOC = ROOT / "docs/FRACTAL_PROTOCOL.md"
BOOK = ROOT / "data/journals/m678/fractal.sqlite"
VERSION = "fractal-1"


class Design(StudyExperiment):
    code: Literal["fractal-1"]


class Register(StudyPlan):
    body: Design


def grid():
    for tariff in FEES:
        for name in RULES:
            for period in DATES:
                for side in (("both", "long", "short") if period == "all" else ("both",)):
                    yield Test(period, tariff, version=name, side=side)
            if name in EXTRA:
                for case in STRESS:
                    yield Test("all", tariff, version=name, case=case)


def config():
    if digest(DOC.read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменён протокол сопровождения")
    return dict(version=VERSION, protocol=PROTOCOL, source=SOURCE, panel=PANEL_KEY,
                previous=exit_report.PRIMARY, hours=HOURS, tests=[t.key for t in grid()])


def register():
    cfg = config()
    root = HOME / digest(cfg)
    (root/"runs").mkdir(parents=True, exist_ok=True)
    save(root/"registration.json", encode(cfg))
    streams = {}
    for name, label in RULES.items():
        design = Design(kind="experiment", code=VERSION, idea=label, universe_on="2026-12-29",
            symbols=list(NAMES), parameters=dict(registration=root.name, holdout=False, source=SOURCE),
            periods=[dict(name=k, start=a, end=b) for k, (a,b) in DATES.items()],
            metrics=list(exit_study.FIELDS), cost_model="H2, обе стороны, минуты М5")
        command = Register(job="fractal-"+digest([root.name,name]), body=design)
        streams[name] = ledger.submit(BOOK, command)["stream"]
    return root, streams


@lru_cache(maxsize=4096)
def close(d):
    return hours(d, primary=True).end


def frames(rows, sizes=(2,4,8), cutoff="2026-12-27"):
    df = pd.DataFrame(rows, columns=["ts", *pa_hours.COLS])
    df["ts"] = pd.to_datetime(df["ts"])
    for frame in sizes:
        group = aggregate_hours(df, frame, cutoff=pd.Timestamp(cutoff))
        if group.bad_source_bars.any():
            raise ValueError("Испорченная часовая свеча")
        full = group.loc[~group.shortened]
        bars = zip(full.index.strftime("%Y-%m-%d %H:%M"), full.confirmed_at.dt.strftime("%Y-%m-%d %H:%M"),
                   full.high, full.low, strict=True)
        yield frame, list(turns(bars, frame)), len(full), len(group)-len(full)


def prepare():
    v = exit_study.prepare(inputs())
    raw = source()
    hourly = pa_hours.prepare(raw)
    if hourly["key"] != HOURS:
        raise ValueError("Отличается исходный ряд 1Ч")
    patch = pa_intraday_check.repair(hourly, raw)
    v.levels, v.trend = {}, {}
    main = sorted(v.main)
    quality = []
    for s in NAMES:
        record = hourly["data"]["symbols"][s]
        if record["missing"]:
            raise ValueError("Разрыв в ряду "+s)
        for size, pivots, n, rest in frames(record["rows"]):
            v.levels[s,size] = organize(pivots, main, close)
            quality.append(dict(symbol=s, frame=size, bars=n, excluded=rest, events=len(pivots),
                                start=record["rows"][0][0], end=record["rows"][-1][0]))
        daily = candles((d, *(v.rows[s][d][k] for k in pa_hours.COLS[:4])) for d in main)
        series = ((b.time+" 00:00", (date.fromisoformat(b.time)+timedelta(days=1)).isoformat()+" 00:00",
                   b.high, b.low) for b in daily)
        points = list(turns(series, 24, lambda i, side: match(daily,i,side)))
        v.levels[s,24] = organize(points, main, close)
        v.trend[s] = structure(points, main)
        quality.append(dict(symbol=s,frame=24,bars=len(main),excluded=0,events=len(points),
                            start=main[0],end=main[-1]))
    return v, dict(frames=quality, patch=patch)


def run(verify):
    root, streams = register()
    print(root.name, len(list(grid())), flush=True)
    prior = exit_report.read()[1]["results"]
    v, quality = prepare()
    results = {}
    with ExitStack() as stack:
        tape = Tape(stack)
        for t in grid():
            stats, body = exit_study.evaluate(v, tape, t, prior, account_type=Structural)
            path = file(root, t)
            if not verify:
                save(path, zlib.compress(body, level=2))
                attempt(streams[t.version], t, stats, book=BOOK, code=VERSION, fields=exit_study.FIELDS)
            if zlib.decompress(path.read_bytes()) != body:
                raise ValueError(t.key)
            results[t.key] = stats
            if len(results)%16 == 0:
                print(len(results), t.key, flush=True)
    failed, proof = audit(streams, results, BOOK, fields=exit_study.FIELDS)
    obj = dict(registration=root.name, ledger=proof, failed=failed, results=results, **quality)
    if not verify:
        save(root/"study.json", encode(obj))
    if json.loads((root/"study.json").read_bytes()) != obj:
        raise ValueError("Повтор не совпал")
    print("OK", len(results), sum(x["control"] for x in results.values()), digest(obj))


if __name__ == "__main__":
    run("--verify" in sys.argv)
