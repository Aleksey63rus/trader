"""Контроль семи интервалов и подготовка префиксов guide7, без запуска E/E.1."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

from analysis.versions import current_versions
from analysis.wavebook.logic import FRAMES
from research.stage3_controls import replay_source
from research.stage3_review import SYMBOLS, baseline, digest, preserve, read_verified, verify

QUARTERS = tuple(f"{y}-{d}" for y in (2023, 2024, 2025) for d in ("03-31", "06-30", "09-30", "12-31"))


def chart_day(value):
    if value == "map":
        return value
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is not None:
        raise ValueError("Нужно местное время Москвы")
    return stamp.date().isoformat() if len(value) == 10 else stamp.isoformat(timespec="seconds")


def prepare_chart(job):
    from analysis.analysis_cache_v2 import load_cached_analysis
    from web.routers import charts

    root, symbol, code, day = job
    started = perf_counter()
    history, _ = charts._load(symbol, code, day)
    parent = charts._higher_timeframe(symbol, code, history)
    key = charts._analysis_key(symbol, code, history, higher=parent)
    warm = load_cached_analysis(key) is not None
    counts, higher, found, htf = charts.analyze_chart(symbol, history, code)
    elapsed = perf_counter() - started
    saved = load_cached_analysis(key)
    if (saved is None or saved["counts"] != counts or saved["found"] != found
            or saved["higher_count"] != htf or charts._analysis_key(symbol, code, history, higher=higher) != key):
        raise ValueError(f"Кэш не совпал {symbol} {code} {day}")
    cached = perf_counter() - started - elapsed
    check = {"symbol": symbol, "day": day, "frame": code, "versions": current_versions(),
             "key": digest(key), "bars": len(history), "last": str(history.index[-1]), "found": len(found),
             "models": digest([c.to_dict() for c in counts])}
    label = (day or "map").replace(":", "")
    ident = f"{symbol}_{label}_{code}_{check['key'][:16]}"
    preserve(root / "checks" / f"{ident}.json", check)
    return ident, check["bars"], check["last"], "warm" if warm else "full", round(elapsed, 3), round(cached, 3)


def prepare_quarter(job):
    root, symbol, day = job
    if (root / "checks" / f"{symbol}_{day}.json").exists():
        _, _, _, receipt, _ = read_verified(*job)
        return symbol, day, "checked", receipt["cached"][:12]
    result = baseline(job)
    check = verify(job)
    return result + (check[-1],)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["charts", "quarters"])
    parser.add_argument("dest", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--days", type=chart_day, nargs="+", default=["map", "2026-12-25", "2026-07-27"])
    args = parser.parse_args()
    if args.action == "charts":
        (args.dest / "checks").mkdir(parents=True, exist_ok=True)
        jobs = [(args.dest, s, code, None if day == "map" else day)
                for day in args.days for s in SYMBOLS for code in FRAMES]
        worker = prepare_chart
    else:
        if not args.source:
            parser.error("Для кварталов нужен исходный снимок --source")
        root = args.dest / "quarters"
        replay_source(args.source, root)
        jobs = [(root, s, day) for s in SYMBOLS for day in QUARTERS]
        worker = prepare_quarter
    # Отдельные группы освобождают память штатного кэша расчётов между сериями.
    size = args.workers * 3
    for start in range(0, len(jobs), size):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(worker, jobs[start:start + size]):
                print(*result, flush=True)


if __name__ == "__main__":
    main()
