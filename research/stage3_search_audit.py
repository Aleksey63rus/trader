"""Короткая диагностика действующего поиска на заранее сохранённых копиях D.

Не меняет лимиты и правила, не оценивает точность и не пишет в базы.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from analysis.count_engine import LAST_SEARCH, _ends_at_swing, prepare_search, publish_from_search
from analysis.data_fingerprint import data_slice_id
from analysis.event_research import code_fingerprint
from analysis.impulse_te import rank_counts
from analysis.market_periods import calendar_weeks
from analysis.wave_chain import prior_chain
from config import RULES_VERSION


def audit(path: Path, symbol: str, bars: int) -> dict:
    if not 80 <= bars <= 150:
        raise ValueError("Короткая проверка допускает от 80 до 150 дневных свечей.")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        frame = pd.read_sql_query(
            "SELECT ts,open,high,low,close,volume FROM candles WHERE timeframe='D' ORDER BY ts DESC LIMIT ?",
            conn, params=(bars,),
        )
    if len(frame) < bars:
        raise ValueError(f"{symbol}: недостаточно свечей в копии")
    frame["ts"] = pd.to_datetime(frame["ts"])
    frame = frame.set_index("ts").sort_index()
    weekly = calendar_weeks(frame, cutoff=frame.index[-1].normalize() + pd.Timedelta(days=1))
    prepared = prepare_search(frame, symbol=symbol, timeframe="D", htf_df=weekly, use_cache=False)
    counts = publish_from_search(prepared)
    report = dict(LAST_SEARCH)
    found = prepared["found"]
    ranked = rank_counts(found, last_price=float(frame["close"].iloc[-1]))
    live = [c for c in ranked if c.pattern not in {"combination_candidate", "complex_zigzag"}
            and not c.overlap_exception and c.status in {"complete", "developing"}]
    swing = report.get("latest_swing")
    recent_candidates = sum(_ends_at_swing(c, swing) for c in live) if swing else 0
    primary = next((c for c in counts if c.role == "primary"), None)
    chain = prior_chain(primary, found) if primary else []
    return {
        "symbol": symbol, "bars": len(frame), "first": str(frame.index[0]), "last": str(frame.index[-1]),
        "slice_sha256": data_slice_id(frame), "weekly_bars": len(weekly),
        "weekend_daily_bars": int((frame.index.day_of_week >= 5).sum()),
        "coarse_swings": len(prepared["coarse"]), "found_total": len(found),
        "preliminary_live": len(live), "latest_swing_candidates": recent_candidates,
        "main_inspected": report.get("inspected"),
        "recent_inspected": report.get("recent_inspected"), "inspect_cap": report.get("inspect_cap"),
        "inspect_limit_hit": report.get("inspect_limit_hit"),
        "swing_window_hit": report.get("swing_window_hit"), "skip_limit_hit": report.get("skip_limit_hit"),
        "impulse_search_outcome": report.get("outcome"),
        "primary": None if primary is None else {"pattern": primary.pattern, "status": primary.status,
            "structure_confirmed": primary.structure_confirmed, "points": primary.points},
        "shown": len(counts), "prior_chain_links": len(chain),
        "note": "Ограниченный срез, не эталон и не оценка точности. Отчёт outcome относится к поиску импульса.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bars", type=int, default=120)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Результат уже существует; выберите новый путь.")
    rows = [audit(args.snapshot_dir / f"{symbol}.sqlite", symbol, args.bars)
            for symbol in ("SBER", "GAZP", "IMOEX2")]
    payload = {"rules_version": RULES_VERSION, "code_sha256": code_fingerprint(), "rows": rows}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    print(json.dumps(rows, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
