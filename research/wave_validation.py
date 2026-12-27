"""Диагностическая серия guide7. Исходы после заморозки выпусков. Без финансовой проверки."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from math import isfinite
from pathlib import Path
from statistics import mean

from analysis.evidence import wilson_interval
from analysis.history import HORIZON_BARS, bad_ohlc_dates
from analysis.indicators import calc_atr
from analysis.scenario_timeline import band
from analysis.versions import current_versions
from analysis.wavebook.logic import POLICY, digest, outcome, paths
from config import ATR_PERIOD
from research.stage3_controls import CONTROLS
from research.stage3_review import DATES, SYMBOLS, preserve, read_verified
from research.wave_series import QUARTERS

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "ELLIOTT_GUIDE7_PROTOCOL.md"


def jobs(dest, source, symbol):
    return [(dest / "quarters" if day in QUARTERS else source / ("base" if day in DATES else "controls"),
             symbol, day) for day in sorted(QUARTERS + DATES + CONTROLS)]


def read(job):
    root, symbol, day = job
    history, prefix, data, receipt, meta = read_verified(*job)
    proposals, excluded = paths(data["counts"], prefix)
    issue = {"symbol": symbol, "day": day, "source": meta["markets"][symbol]["sha256"],
             "calculation": receipt["cached"], "formed": len(prefix)-1, "pathCount": len(proposals),
             "excluded": [x["cause"] for x in excluded], "events": []}
    close = float(prefix.close.iloc[-1])
    atr = float(calc_atr(prefix, ATR_PERIOD).iloc[-1])
    for q in proposals:
        item = {**q, "index": issue["formed"], "day": day, "symbol": symbol, "group": None}
        if isfinite(atr) and atr > 0:
            item["group"] = [symbol, q["role"], q["pattern"], q["wave"], q["direction"], q["boundary"],
                             band(abs(q["target"]-close), atr), band(abs(q["cancel"]-close), atr)]
        issue["events"].append(item)
    # Только здесь считываем будущее для исхода неизменяемых условий.
    end = len(prefix) + HORIZON_BARS
    for item in issue["events"]:
        item["end"] = end - 1
        item["quality"] = not bad_ohlc_dates(history.iloc[:end])
        if end > len(history):
            item.update(state="pending", until=None)
            continue
        state, _ = outcome(history.iloc[:end], item)
        item.update(state="expired" if state == "pending" else state, until=str(history.index[end-1].date()))
    return issue


def episodes(cases):
    unique, seen, repeated = [], set(), 0
    for case in sorted(cases, key=lambda c: c["day"]):
        for item in case["events"]:
            tokens = {(case["symbol"], s) for s in [item["event"], *item["models"]]}
            if not seen.isdisjoint(tokens):
                repeated += 1
            else:
                unique.append(item)
            seen.update(tokens)
    return unique, repeated


def disjoint(rows):
    chosen = []
    for item in sorted(rows, key=lambda x: x["index"]):
        if not chosen or item["index"] >= chosen[-1]["end"]:
            chosen.append(item)
    return chosen


def metrics(scored):
    if not scored:
        return {"n": 0, "brier": None, "baseBrier": None, "calibration": None, "wilson": None}
    bins = []
    for i in range(5):
        sample = [(p, y) for p, _, y in scored if min(int(5*p), 4) == i]
        if sample:
            bins.append({"bin": i, "n": len(sample), "difference": abs(mean(p-y for p, y in sample))})
    return {"n": len(scored), "brier": mean((p-y)**2 for p, _, y in scored),
            "baseBrier": mean((b-y)**2 for _, b, y in scored), "calibration": bins,
            "wilson": wilson_interval(sum(y for _, _, y in scored), len(scored))}


def evaluate(events, year):
    if len({e["symbol"] for e in events}) > 1:
        raise ValueError("Нельзя смешивать разные инструменты")
    comparable, selected = [], []
    for item in events:
        if item["day"][:4] != year:
            continue
        before = [x for x in events if x["end"] <= item["index"] and x["until"] <= item["day"]]
        base = disjoint(before)
        group = disjoint([x for x in before if x["group"] == item["group"]])
        if not group or not base:
            continue
        comparable.append(item)
        if selected and item["index"] < selected[-1][0]["end"]:
            continue
        detailed = mean(int(g["state"] == "target_first") for g in group)
        naive = mean(int(g["state"] == "target_first") for g in base)
        selected.append((item, (detailed, naive, int(item["state"] == "target_first"))))
    return {"comparable": len(comparable), **metrics([score for _, score in selected])}


def summary(cases):
    if len({c["source"] for c in cases}) != 1 or len({c["symbol"] for c in cases}) != 1:
        raise ValueError("Неодинаковые источники серии")
    unique, repeated = episodes(cases)
    complete = [x for x in unique if x["until"] and x["until"][:4] == x["day"][:4]]
    eligible = [x for x in complete if x["group"] and x["quality"] and x["proven"]]
    return {"slices": len(cases), "paths": sum(c["pathCount"] for c in cases),
            "unique": len(unique), "dependent": repeated, "completeSameYear": len(complete),
            "events": dict(Counter(x["state"] for x in unique)), "confirmedEligible": len(eligible),
            "excluded": dict(Counter(cause for c in cases for cause in c["excluded"])),
            "checks": {y: evaluate(eligible, y) for y in ("2025", "2026")},
            "publication": False, "status": "insufficient_data"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if HORIZON_BARS != 20:
        raise ValueError("Изменён горизонт исходного протокола")
    result = {"policy": POLICY, "versions": current_versions(), "symbols": {},
              "protocol": hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for symbol in SYMBOLS:
            series = list(pool.map(read, jobs(args.dest, args.source, symbol)))
            report = summary(series)
            report["episodesHash"] = digest(series)
            preserve(args.dest / f"{symbol}_observations.json", series)
            result["symbols"][symbol] = report
            print(symbol, report, flush=True)
    preserve(args.dest / "validation.json", result)
    print("SHA-256", digest(result))


if __name__ == "__main__":
    main()
