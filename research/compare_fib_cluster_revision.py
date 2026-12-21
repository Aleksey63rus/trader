"""Сравнение двух версий на сохранённом дневном срезе, без изменения источников.

Снимок содержит таблицы metadata, daily, baseline и baseline_weekly. Результат
создаётся в новом SQLite-файле; существующие файлы не перезаписываются.
"""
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
from config import ARCHIVED_E_RULES_VERSION, RULES_VERSION


def wave_identity(item: dict) -> tuple:
    return (
        item.get("pattern"), item.get("direction"), item.get("status"),
        item.get("current_wave"), item.get("current_wave_status"),
        tuple((p.get("timestamp"), p.get("price"), p.get("kind"), p.get("confirmed_idx"))
              for p in item.get("points", [])),
    )


EVENT_FIELDS = ("pattern", "wave", "direction", "status", "target", "cancel", "boundary",
                "issued", "initialClose", "ended")


def event_identity(item: dict) -> tuple:
    return tuple(item.get(key) for key in EVENT_FIELDS)


def _clusters(hypotheses: list[dict]) -> int:
    return sum(target.get("kind") == "cluster" for count in hypotheses for target in count.get("targets", []))


def compare(old: dict, new: dict) -> dict:
    before, after = old["hypotheses"], new["hypotheses"]
    old_s = old["scenario_panel"]["scenarios"]
    new_s = new["scenario_panel"]["scenarios"]
    old_map = {wave_identity(item): item for item in before}
    new_map = {wave_identity(item): item for item in after}
    shared = old_map.keys() & new_map.keys()
    score_changed = sum(
        (old_map[key].get("score"), old_map[key].get("score_coverage"), old_map[key].get("guidelines_hit"))
        != (new_map[key].get("score"), new_map[key].get("score_coverage"), new_map[key].get("guidelines_hit"))
        for key in shared
    )
    return {
        "symbol": new["symbol"], "date": new["scenario_panel"]["asOf"],
        "rank_changed": [wave_identity(x) for x in before] != [wave_identity(x) for x in after],
        "primary_wave_changed": wave_identity(before[0]) != wave_identity(after[0]),
        "primary_scenario_changed": event_identity(old_s[0]) != event_identity(new_s[0]),
        "any_scenario_changed": [event_identity(x) for x in old_s] != [event_identity(x) for x in new_s],
        "matched_counts_with_score_changes": score_changed,
        "old_clusters": _clusters(before), "new_clusters": _clusters(after),
        "old_primary": dict(zip(EVENT_FIELDS, event_identity(old_s[0]))),
        "new_primary": dict(zip(EVENT_FIELDS, event_identity(new_s[0]))),
    }


def _calculate(item: tuple) -> tuple[str, dict, dict]:
    snapshot_path, symbol, end, digest, old_raw, weekly_bars, weekly_digest = item
    os.environ["INVESTOR_ANALYSIS_CACHE"] = "0"
    with sqlite3.connect(Path(snapshot_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        frame = pd.read_sql_query(
            "SELECT ts,open,high,low,close,volume,value,source FROM daily WHERE symbol=? ORDER BY ts",
            db, params=(symbol,), parse_dates=["ts"], index_col="ts",
        )
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: пустой или неупорядоченный срез")
    if str(frame.index[-1].date()) != end or data_slice_id(frame) != digest:
        raise ValueError(f"{symbol}: дневной срез не совпадает со снимком")
    weekly = calendar_weeks(frame)
    if len(weekly) != weekly_bars or (None if weekly.empty else data_slice_id(weekly)) != weekly_digest:
        raise ValueError(f"{symbol}: недельный контекст отличается от исходного")
    clear_htf_cache()
    counts = analyze(frame, symbol=symbol, timeframe="D", degree="intermediate",
                     htf_df=None if weekly.empty else weekly)
    snapshot = f"{symbol}:D:{digest[:16]}:{RULES_VERSION}"
    panel = build_scenario_panel(symbol=symbol, frame=frame, counts=counts, snapshot=snapshot,
                                 weekly_bars=len(weekly))
    hypotheses = [item.to_dict() for item in counts]
    if not hypotheses or not panel["scenarios"] or any(h["rules_version"] != RULES_VERSION for h in hypotheses):
        raise ValueError(f"{symbol}: нет разметки или сценариев новой версии")
    if panel["horizon"] is not None or any(s.get("estimate") is not None or s.get("horizon") is not None
                                           for s in panel["scenarios"]):
        raise ValueError(f"{symbol}: неожиданная вероятность или срок")
    for count in hypotheses:
        for cluster in (t for t in count.get("targets", []) if t.get("kind") == "cluster"):
            names = {level.get("measurement") for level in cluster.get("levels", [])}
            if None in names or len(names) < 2 or cluster.get("hits") != len(names) or set(cluster["measurements"]) != names:
                raise ValueError(f"{symbol}: неверные источники кластера")
    old = json.loads(old_raw)
    if old["data_slice_id"] != digest or any(h["rules_version"] != ARCHIVED_E_RULES_VERSION for h in old["hypotheses"]):
        raise ValueError(f"{symbol}: исходный результат не относится к прежней версии и срезу")
    if any(s.get("estimate") is not None or s.get("horizon") is not None for s in old["scenario_panel"]["scenarios"]):
        raise ValueError(f"{symbol}: исходная панель содержит оценку или срок")
    new = {"symbol": symbol, "data_slice_id": digest, "weekly_bars": len(weekly),
           "hypotheses": hypotheses, "scenario_panel": panel}
    return symbol, new, compare(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source, output = args.snapshot.resolve(), args.output.resolve()
    if source == output or not source.is_file() or output.exists() or not 1 <= args.workers <= 8:
        raise SystemExit("Нужны существующий снимок, новый файл результата и от 1 до 8 процессов.")
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT m.symbol,m.end,m.ohlcv_sha256,b.payload_json,w.bars,w.ohlcv_sha256 "
            "FROM metadata m JOIN baseline b USING(symbol) JOIN baseline_weekly w USING(symbol) ORDER BY m.symbol"
        ).fetchall()
    if len(rows) != 23:
        raise SystemExit("В снимке отсутствуют данные, старые результаты или недельные срезы 23 инструментов.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb"):
        pass
    with source.open("rb") as fp:
        source_hash = hashlib.file_digest(fp, "sha256").hexdigest()
    db = sqlite3.connect(output)
    db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE results (symbol TEXT PRIMARY KEY, payload_json TEXT NOT NULL, comparison_json TEXT NOT NULL)")
    db.execute("CREATE TABLE errors (symbol TEXT PRIMARY KEY, message TEXT NOT NULL)")
    db.executemany("INSERT INTO metadata VALUES (?,?)", [
        ("source_sha256", source_hash), ("rules_version", RULES_VERSION),
        ("code_sha256", code_fingerprint()), ("created_utc", datetime.now(timezone.utc).isoformat()),
        ("status", "running"),
    ])
    db.commit()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(_calculate, (str(source), *row)): row[0] for row in rows}
            for job in as_completed(jobs):
                symbol = jobs[job]
                try:
                    _, payload, result = job.result()
                    db.execute("INSERT INTO results VALUES (?,?,?)", (
                        symbol, json.dumps(payload, ensure_ascii=False, allow_nan=False),
                        json.dumps(result, ensure_ascii=False, allow_nan=False),
                    ))
                    print("RESULT", json.dumps(result, ensure_ascii=False), flush=True)
                except Exception as exc:
                    db.execute("INSERT INTO errors VALUES (?,?)", (symbol, repr(exc)))
                    print("ERROR", symbol, repr(exc), flush=True)
                db.commit()
        errors = db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        done = db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        status = "complete" if not errors and done == 23 else "incomplete"
        db.execute("UPDATE metadata SET value=? WHERE key='status'", (status,))
        db.commit()
        print("SUMMARY", status, done, "из 23; ошибок:", errors, flush=True)
        if status != "complete":
            raise SystemExit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
