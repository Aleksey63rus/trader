"""Сравнить сохранённый fib1 и текущую методику на одном снимке без записи в источники."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from analysis.count_engine import analyze, clear_htf_cache
from analysis.data_fingerprint import data_slice_id
from analysis.event_research import code_fingerprint
from analysis.market_periods import calendar_weeks
from analysis.scenario_panel import build_scenario_panel
from config import RULES_VERSION
from research.compare_fib_cluster_revision import event_identity, wave_identity


def _primary_scenario(payload: dict) -> dict | None:
    scenarios = payload["scenario_panel"]["scenarios"]
    return scenarios[0] if scenarios else None


def compare(previous: dict, current: dict) -> dict:
    """Пустая панель — отдельное состояние, а не ошибка и не нулевая вероятность."""
    old_waves = previous["hypotheses"]
    new_waves = current["hypotheses"]
    old_primary = old_waves[0] if old_waves else None
    new_primary = new_waves[0] if new_waves else None
    old_scenario = _primary_scenario(previous)
    new_scenario = _primary_scenario(current)
    old_event = None if old_scenario is None else event_identity(old_scenario)
    new_event = None if new_scenario is None else event_identity(new_scenario)
    return {
        "primary_wave_changed": (None if old_primary is None else wave_identity(old_primary))
        != (None if new_primary is None else wave_identity(new_primary)),
        "selection_changed": [wave_identity(x) for x in old_waves] != [wave_identity(x) for x in new_waves],
        "primary_scenario_changed": old_event != new_event,
        "old_primary_wave": None if old_primary is None else {
            key: old_primary.get(key) for key in ("pattern", "direction", "status", "current_wave")
        },
        "new_primary_wave": None if new_primary is None else {
            key: new_primary.get(key) for key in ("pattern", "direction", "status", "current_wave")
        },
        "old_primary_scenario": None if old_scenario is None else {
            key: old_scenario.get(key) for key in ("wave", "direction", "status", "target", "cancel")
        },
        "new_primary_scenario": None if new_scenario is None else {
            key: new_scenario.get(key) for key in ("wave", "direction", "status", "target", "cancel")
        },
        "old_scenarios": len(previous["scenario_panel"]["scenarios"]),
        "new_scenarios": len(current["scenario_panel"]["scenarios"]),
    }


def _calculate(job: tuple) -> tuple[str, dict, dict]:
    snapshot_path, symbol, end, digest, weekly_count, weekly_digest, previous_raw = job
    os.environ["INVESTOR_ANALYSIS_CACHE"] = "0"
    with sqlite3.connect(Path(snapshot_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        frame = pd.read_sql_query(
            "SELECT ts,open,high,low,close,volume,value,source FROM daily WHERE symbol=? ORDER BY ts",
            db, params=(symbol,), parse_dates=["ts"], index_col="ts",
        )
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: пустой или неупорядоченный ряд")
    if str(frame.index[-1].date()) != end or data_slice_id(frame) != digest:
        raise ValueError(f"{symbol}: дневные свечи отличаются от снимка")
    weekly = calendar_weeks(frame)
    if len(weekly) != weekly_count or (None if weekly.empty else data_slice_id(weekly)) != weekly_digest:
        raise ValueError(f"{symbol}: недельный контекст отличается от снимка")
    previous = json.loads(previous_raw)
    if previous["data_slice_id"] != digest or any(
        count["rules_version"] != "TE-2026-12-fib1" for count in previous["hypotheses"]
    ):
        raise ValueError(f"{symbol}: старая разметка не относится к тому же срезу и версии fib1")

    clear_htf_cache()
    counts = analyze(frame, symbol=symbol, timeframe="D", degree="intermediate",
                     htf_df=None if weekly.empty else weekly)
    hypotheses = [count.to_dict() for count in counts]
    if not hypotheses or any(count["rules_version"] != RULES_VERSION for count in hypotheses):
        raise ValueError(f"{symbol}: отсутствует статус счёта или версия не совпадает")
    snapshot = f"{symbol}:D:{digest[:16]}:{RULES_VERSION}"
    panel = build_scenario_panel(symbol=symbol, frame=frame, counts=counts, snapshot=snapshot,
                                 weekly_bars=len(weekly))
    if panel["horizon"] is not None or any(
        scenario.get("estimate") is not None or scenario.get("horizon") is not None
        for scenario in panel["scenarios"]
    ):
        raise ValueError(f"{symbol}: требуется отдельно проверить допуск вероятности или срока")
    for count in hypotheses:
        for cluster in (target for target in count.get("targets", []) if target.get("kind") == "cluster"):
            names = {item.get("measurement") for item in cluster.get("levels", [])}
            if None in names or len(names) < 2 or cluster.get("hits") != len(names) or set(cluster["measurements"]) != names:
                raise ValueError(f"{symbol}: некорректные построения кластера")
    current = {"symbol": symbol, "data_slice_id": digest, "weekly_bars": len(weekly),
               "hypotheses": hypotheses, "scenario_panel": panel}
    result = {"symbol": symbol, "date": panel["asOf"], **compare(previous, current)}
    return symbol, current, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    snapshot, previous, output = (path.resolve() for path in (args.snapshot, args.previous, args.output))
    if (not snapshot.is_file() or not previous.is_file() or output.exists() or
            len({snapshot, previous, output}) != 3 or not 1 <= args.workers <= 8):
        raise SystemExit("Нужны два существующих источника, новый файл и от 1 до 8 процессов.")
    with snapshot.open("rb") as fp:
        snapshot_hash = hashlib.file_digest(fp, "sha256").hexdigest()
    with previous.open("rb") as fp:
        previous_hash = hashlib.file_digest(fp, "sha256").hexdigest()
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True) as db:
        source_rows = db.execute(
            "SELECT m.symbol,m.end,m.ohlcv_sha256,w.bars,w.ohlcv_sha256 "
            "FROM metadata m JOIN baseline_weekly w USING(symbol) ORDER BY m.symbol"
        ).fetchall()
    with sqlite3.connect(previous.as_uri() + "?mode=ro", uri=True) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        old = dict(db.execute("SELECT symbol,payload_json FROM results"))
        if (metadata.get("status") != "complete" or metadata.get("source_sha256") != snapshot_hash or
                metadata.get("rules_version") != "TE-2026-12-fib1" or
                db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]):
            raise SystemExit("Предыдущее сравнение не завершено или относится к другому снимку.")
    if len(source_rows) != 23 or {row[0] for row in source_rows} != set(old):
        raise SystemExit("Список срезов и предыдущих результатов должен содержать те же 23 инструмента.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb"):
        pass
    db = sqlite3.connect(output)
    db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE results (symbol TEXT PRIMARY KEY, payload_json TEXT NOT NULL, comparison_json TEXT NOT NULL)")
    db.execute("CREATE TABLE errors (symbol TEXT PRIMARY KEY, message TEXT NOT NULL)")
    db.executemany("INSERT INTO metadata VALUES (?,?)", [
        ("snapshot_sha256", snapshot_hash), ("previous_sha256", previous_hash),
        ("previous_rules", metadata["rules_version"]), ("rules_version", RULES_VERSION),
        ("code_sha256", code_fingerprint()), ("created_utc", datetime.now(timezone.utc).isoformat()),
        ("status", "running"),
    ])
    db.commit()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(_calculate, (str(snapshot), *row, old[row[0]])): row[0] for row in source_rows}
            for future in as_completed(jobs):
                symbol = jobs[future]
                try:
                    _, payload, comparison = future.result()
                    db.execute("INSERT INTO results VALUES (?,?,?)", (
                        symbol, json.dumps(payload, ensure_ascii=False, allow_nan=False),
                        json.dumps(comparison, ensure_ascii=False, allow_nan=False),
                    ))
                    print("RESULT", json.dumps(comparison, ensure_ascii=False), flush=True)
                except Exception as exc:
                    db.execute("INSERT INTO errors VALUES (?,?)", (symbol, repr(exc)))
                    print("ERROR", symbol, repr(exc), flush=True)
                db.commit()
        errors = db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        done = db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        status = "complete" if done == 23 and not errors else "incomplete"
        db.execute("UPDATE metadata SET value=? WHERE key='status'", (status,))
        db.commit()
        print("SUMMARY", status, done, "из 23; ошибок:", errors, flush=True)
        if status != "complete":
            raise SystemExit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
