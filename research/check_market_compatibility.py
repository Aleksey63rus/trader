"""Сверка результатов с текущими дневными рядами. Исходные базы не изменяются.

Запуск из корня проекта: python -m research.check_market_compatibility
Отпечаток ежедневного ряда фиксирует только состояние на момент этой проверки.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing

import pandas as pd

from analysis.history import ROOT, quality_report, snapshot_id
from analysis.data_fingerprint import data_slice_id
from research.verify_stage_e import OUT, replay_price


def inspect(summary_path):
    meta = json.loads(summary_path.read_text(encoding="utf8"))
    symbol = meta["symbol"]
    path = ROOT / "data" / "markets" / f"{symbol}.sqlite"
    episode_path = summary_path.with_name(f"{symbol}_episodes.json")
    rows = json.loads(episode_path.read_text(encoding="utf8"))["E5"]
    def file_state(file):
        try:
            stat = file.stat()
            return stat.st_mtime_ns, stat.st_size
        except FileNotFoundError:
            return None

    wal = path.with_name(path.name + "-wal")
    before = file_state(path), file_state(wal)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        frame = pd.read_sql_query(
            "SELECT ts,open,high,low,close,volume FROM candles WHERE timeframe='D' ORDER BY ts",
            connection, parse_dates=["ts"], index_col="ts",
        )
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    digest = snapshot_id(path)
    after = file_state(path), file_state(wal)
    bad_dates, bad_points, bad_outcomes, bad_clusters = [], [], [], []
    highs, lows = frame.high.tolist(), frame.low.tolist()
    for row in rows:
        if row.get("kind") == "unlabeled":
            continue
        i = row["formed_idx"]
        key = row.get("episode_id", "?")
        if (i >= len(frame) or row["formed_at"][:10] != str(frame.index[i].date())
                or not math.isclose(float(frame.close.iloc[i]), float(row["close"]), abs_tol=1e-8)):
            bad_dates.append(key)
            continue
        for point in row.get("points", []):
            idx = point["idx"]
            if (idx >= len(frame) or point["timestamp"][:10] != str(frame.index[idx].date())
                    or not math.isclose(float(point["price"]),
                        float(frame.high.iloc[idx] if point["kind"] == "HIGH" else frame.low.iloc[idx]),
                        abs_tol=1e-8)):
                bad_points.append(key)
                break
        if row["kind"] == "completed_structure":
            if row["outcome"] != "completed_structure":
                bad_outcomes.append(key)
            continue
        result = replay_price(row, row.get("primary_target"), highs, lows)
        if result != (row["outcome"], row.get("bars_to_event"), row.get("event_idx")):
            bad_outcomes.append(key)
        for target, result in zip(row.get("clusters", []), row.get("cluster_outcomes", []), strict=True):
            if replay_price(row, target, highs, lows) != (result["outcome"], result["bars_to_event"], result["event_idx"]):
                bad_clusters.append(key)
    return {
        "recorded_snapshot": meta["snapshot"], "current_snapshot": digest,
        "file_unchanged_during_read": before == after, "sqlite_journal_mode": journal_mode,
        "wal_bytes_during_read": 0 if before[1] is None else before[1][1],
        "file_hash_matches_recorded": meta["snapshot"] == digest,
        "current_daily_hash": data_slice_id(frame),
        "current_daily_bars": len(frame), "current_daily_start": str(frame.index[0].date()),
        "current_daily_end": str(frame.index[-1].date()), "current_bad_ohlc": quality_report(frame, symbol)["bad_ohlc"],
        "calendar_matches": meta.get("calendar") == [str(t.date()) for t in frame.index],
        "episodes": len(rows), "wrong_formation_dates_or_closes": bad_dates,
        "wrong_points": bad_points, "different_outcomes": bad_outcomes, "different_cluster_outcomes": bad_clusters,
        "limitation": "Первоначальный полный дневной ряд и его отдельный отпечаток не сохранены. Проверка отдельных событий не доказывает равенство всей истории. Файловая сумма SQLite не включает журнал WAL.",
    }


if __name__ == "__main__":
    report = {}
    for path in sorted((OUT / "markets").glob("*_summary.json")):
        result = inspect(path)
        symbol = path.name.removesuffix("_summary.json")
        report[symbol] = result
        print(symbol, "file=", result["file_hash_matches_recorded"], "daily_bars=", result["current_daily_bars"],
              "dates=", len(result["wrong_formation_dates_or_closes"]), "points=", len(result["wrong_points"]),
              "outcomes=", len(result["different_outcomes"]), "quality=", result["current_bad_ohlc"], flush=True)
    (OUT / "market_compatibility.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
