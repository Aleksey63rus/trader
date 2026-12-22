"""Запуск аналитического бэктеста этапа E. Финансовый результат не считается."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import HORIZON_BARS, WARMUP_BARS, load_history, quality_report, snapshot_id, snapshot_path
from analysis.research_e import (
    advance_active,
    analyze_prefix,
    build_e1,
    evaluate_episode,
    freeze_hypothesis,
    hypotheses_for_mode,
    median_distances,
    summarize,
    walk_symbol,
)
from config import RULES_VERSION
from research.archive_guard import require_archive_write, require_original_rules

ORIGINAL_OUT = ROOT / "research" / "stage_e"
OUT = ORIGINAL_OUT


def _settings() -> dict:
    return {
        "horizon_bars": HORIZON_BARS,
        "warmup_bars": WARMUP_BARS,
        "timeframe": "D",
        "rules_version": RULES_VERSION,
        "rank_working": "score",
        "protocol": "docs/STAGE_E_PROTOCOL.md",
    }


def _day_payload(frame: pd.DataFrame, idx: int, symbol: str, snapshot: str, settings: dict) -> dict:
    formed_at = str(frame.index[idx])
    close = float(frame["close"].iloc[idx])
    plain = analyze_prefix(frame, idx, symbol, mtf=False, use_cache=True)
    multi = analyze_prefix(frame, idx, symbol, mtf=True, use_cache=True)
    mapping = {
        "E2": (plain, "rules"),
        "E3": (plain, "score"),
        "E4": (plain, "score_coverage"),
        "E5": (multi, "score"),
        "E6": (multi, "score_coverage"),
    }
    payload = {"idx": idx, "formed_at": formed_at, "modes": {}}
    for name, (prepared, mode) in mapping.items():
        counts = hypotheses_for_mode(prepared, mode)
        rows = []
        if not counts or counts[0].status == "unlabeled":
            rows.append(
                {
                    "identity": (symbol, name, "unlabeled"),
                    "kind": "unlabeled",
                    "formed_at": formed_at,
                    "formed_idx": idx,
                    "role": "primary",
                    "observations": 1,
                    "last_seen": formed_at,
                    "pattern": "unlabeled",
                    "direction": "UP",
                    "current_wave": "unknown",
                }
            )
        else:
            for count in counts:
                frozen = freeze_hypothesis(count, formed_at=formed_at, formed_idx=idx, close=close)
                frozen["experiment"] = name
                frozen["data_snapshot_id"] = snapshot
                frozen["settings"] = settings
                frozen["htf_structure_confirmed"] = prepared["report"].get("htf_structure_confirmed")
                frozen["identity"] = list(frozen["identity"])
                rows.append(frozen)
        payload["modes"][name] = rows
    return payload


_WORKER_FRAME: pd.DataFrame | None = None
_WORKER_SYMBOL = ""
_WORKER_SNAPSHOT = ""
_WORKER_SETTINGS: dict = {}


def _init_worker(path: str, symbol: str, snapshot: str, settings: dict) -> None:
    global _WORKER_FRAME, _WORKER_SYMBOL, _WORKER_SNAPSHOT, _WORKER_SETTINGS
    from core.data_loader import load_csv

    _WORKER_FRAME = load_csv(path)
    _WORKER_SYMBOL = symbol
    _WORKER_SNAPSHOT = snapshot
    _WORKER_SETTINGS = settings


def _worker(idx: int) -> dict:
    assert _WORKER_FRAME is not None
    return _day_payload(_WORKER_FRAME, idx, _WORKER_SYMBOL, _WORKER_SNAPSHOT, _WORKER_SETTINGS)


def _restore_identity(row: dict) -> dict:
    ident = row.get("identity")
    if isinstance(ident, list):
        row["identity"] = tuple(_freeze(item) for item in ident)
    return row


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def stitch(frame: pd.DataFrame, days: list[dict], symbol: str, snapshot: str, settings: dict) -> dict:
    observations = {name: [] for name in ("E2", "E3", "E4", "E5", "E6")}
    active = {name: {} for name in observations}
    for day in days:
        for name, rows in day["modes"].items():
            restored = [_restore_identity(dict(row)) for row in rows]
            active[name] = advance_active(observations[name], active[name], restored)
    evaluated = {name: [evaluate_episode(frame, item) for item in rows] for name, rows in observations.items()}
    target_distance, stop_distance = median_distances(evaluated["E3"])
    evaluated["E1"] = [evaluate_episode(frame, item) for item in build_e1(frame, target_distance, stop_distance)]
    observation_count = len(days)
    summary = {
        name: summarize(
            rows,
            observation_count,
            sum(item["observations"] for item in rows if item["kind"] == "unlabeled"),
        )
        for name, rows in evaluated.items()
    }
    return {
        "symbol": symbol,
        "snapshot": snapshot,
        "quality": quality_report(frame, symbol),
        "e1_distances": {"target": target_distance, "stop": stop_distance},
        "episodes": evaluated,
        "summary": summary,
        "settings": settings,
    }


def run_symbol(symbol: str, *, workers: int, start: int, end: int | None, sequential: bool) -> dict:
    frame, _name, source = load_history(symbol)
    path, _ = snapshot_path(symbol)
    snapshot = snapshot_id(path)
    settings = _settings()
    settings["source"] = source
    settings["retrieved"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last = len(frame) - 1 if end is None else end
    started = time.perf_counter()
    if sequential or workers <= 1:
        result = walk_symbol(frame, symbol, snapshot=snapshot, settings=settings, start=start, end=last)
    else:
        indexes = list(range(start, last + 1))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(path), symbol, snapshot, settings),
        ) as pool:
            days = list(pool.map(_worker, indexes, chunksize=4))
        days.sort(key=lambda item: item["idx"])
        result = stitch(frame, days, symbol, snapshot, settings)
    result["elapsed_sec"] = round(time.perf_counter() - started, 3)
    result["bars"] = int(len(frame))
    result["analyzed_bars"] = last - start + 1
    return result


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and pd.isna(value):
        return None
    return value


def save_result(result: dict) -> None:
    require_archive_write(OUT, ORIGINAL_OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    symbol = result["symbol"]
    (OUT / f"{symbol}_summary.json").write_text(
        json.dumps(_json_ready({key: result[key] for key in result if key != "episodes"}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rows = []
    for name, episodes in result["episodes"].items():
        for episode in episodes:
            rows.append(
                {
                    "experiment": name,
                    "episode_id": episode.get("episode_id"),
                    "formed_at": episode.get("formed_at"),
                    "last_seen": episode.get("last_seen"),
                    "observations": episode.get("observations"),
                    "kind": episode.get("kind"),
                    "pattern": episode.get("pattern"),
                    "direction": episode.get("direction"),
                    "current_wave": episode.get("current_wave"),
                    "role": episode.get("role"),
                    "score": episode.get("score"),
                    "score_coverage": episode.get("score_coverage"),
                    "outcome": episode.get("outcome"),
                    "bars_to_event": episode.get("bars_to_event"),
                    "close": episode.get("close"),
                    "invalidation_price": episode.get("invalidation_price"),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / f"{symbol}_episodes.csv", index=False)
    (OUT / f"{symbol}_episodes.json").write_text(
        json.dumps(_json_ready(result["episodes"]), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="SBER,IMOEX")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--start", type=int, default=WARMUP_BARS)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--measure-bars", type=int, default=0)
    parser.add_argument("--out", default=str(ORIGINAL_OUT))
    args = parser.parse_args()
    OUT = Path(args.out)
    require_archive_write(OUT, ORIGINAL_OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.measure_bars:
        frame, _name, _source = load_history("SBER")
        end = min(len(frame) - 1, WARMUP_BARS + args.measure_bars - 1)
        t0 = time.perf_counter()
        walk_symbol(frame, "SBER", snapshot="measure", settings=_settings(), start=WARMUP_BARS, end=end)
        elapsed = time.perf_counter() - t0
        measure = {"bars": end - WARMUP_BARS + 1, "elapsed_sec": round(elapsed, 3)}
        (OUT / "measure.json").write_text(json.dumps(measure, indent=2), encoding="utf-8")
        print(json.dumps(measure))
        return
    end = None if args.end < 0 else args.end
    reports = []
    for symbol in [item.strip() for item in args.symbols.split(",") if item.strip()]:
        result = run_symbol(symbol, workers=args.workers, start=args.start, end=end, sequential=args.sequential)
        save_result(result)
        reports.append({key: result[key] for key in result if key != "episodes"})
        print(symbol, "elapsed", result["elapsed_sec"], "episodes", {name: len(rows) for name, rows in result["episodes"].items()})
    (OUT / "run.json").write_text(json.dumps(_json_ready(reports), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
