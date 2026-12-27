"""Дополнительные срезы на зафиксированных рядах этапа 3, отдельно от исходной серии."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analysis.versions import current_versions
from research.stage3_review import DATES, SYMBOLS, baseline, digest, engine_id, load_input, preserve, verify

# Третьи среды выбранных месяцев, без подбора даты по положению экстремума.
CONTROLS = tuple(f"2026-{md}" for md in ("02-18", "04-15", "08-19", "09-16", "11-18", "12-16"))
ORDER = ("GAZP", "IMOEX2", "SBER")


def prepare(source, target):
    if target.resolve() == source.resolve() or set(CONTROLS).intersection(DATES):
        raise ValueError("Дополнительная серия должна храниться отдельно")
    target.mkdir(parents=True, exist_ok=True)
    original = json.loads((source / "manifest.json").read_bytes())
    for symbol in SYMBOLS:
        frame, _ = load_input(source, symbol)
        if not all(day in frame.index for day in CONTROLS):
            raise ValueError(f"Нет выбранной дневной свечи {symbol}")
        preserve(target / f"{symbol}.json", json.loads((source / f"{symbol}.json").read_bytes()))
    # Исходный манифест остаётся неизменным. Даты новой серии описаны отдельно.
    preserve(target / "manifest.json", original)
    preserve(target / "series.json", {"source": digest(original), "dates": CONTROLS})
    (target / "checks").mkdir(exist_ok=True)


def replay_source(source, target):
    """Переносим только исходные свечи. Старая версия остаётся в собственном каталоге."""
    if target.resolve() == source.resolve():
        raise ValueError("Нужен новый каталог")
    meta = json.loads((source / "manifest.json").read_bytes())
    target.mkdir(parents=True, exist_ok=True)
    for symbol in SYMBOLS:
        snapshot = json.loads((source / f"{symbol}.json").read_bytes())
        if digest(snapshot) != meta["markets"][symbol]["sha256"]:
            raise ValueError("Нарушена целостность исходных свечей")
        preserve(target / f"{symbol}.json", snapshot)
    preserve(target / "manifest.json", {**meta, "code": engine_id(), "versions": current_versions(),
                                         "parent": digest(meta)})
    (target / "checks").mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--replay-all", action="store_true", help="Новая версия на всех 48 срезах")
    args = parser.parse_args()
    if args.replay_all:
        source, extra = args.target / "base", args.target / "controls"
        replay_source(args.source, source)
        prepare(source, extra)
        jobs = [(root, s, d) for s in ORDER for root, dates in ((source, DATES), (extra, CONTROLS)) for d in dates]
    else:
        prepare(args.source, args.target)
        jobs = [(args.target, s, d) for s in ORDER for d in CONTROLS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for worker in (baseline, verify):
            for row in pool.map(worker, jobs):
                print(worker.__name__, *row, flush=True)


if __name__ == "__main__":
    main()
