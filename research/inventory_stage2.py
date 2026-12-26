"""Инвентаризация 21 рабочего ряда этапа 2. Только чтение исходных баз."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from analysis.chart_history import TIMEFRAMES, load_chart_frame
from analysis.contour import ACTIVE_SYMBOLS
from analysis.data_fingerprint import data_slice_id
from analysis.history import bad_ohlc_dates, load_sqlite_daily, market_db_path
from analysis.market_periods import DATA_TIMEZONE
from market_sessions.calendar import load_evidence, session_for
from market_sessions.history import market_for

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "1H": "ISS 1H",
    "D": "ISS D",
    "2H": "производный из 1H",
    "4H": "производный из 1H",
    "8H": "производный из 1H",
    "W": "производный из D, календарная неделя пн-вс",
    "M": "производный из D, календарный месяц",
}


def _saved_tail(symbol: str, timeframe: str) -> str | None:
    path = market_db_path(symbol)
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        if timeframe in {"1H", "D"}:
            row = conn.execute(
                "SELECT MAX(ts) FROM candles WHERE timeframe=?", (timeframe,)
            ).fetchone()
            return None if not row or row[0] is None else str(row[0])
        derived = ROOT / "data" / "derived_periods" / f"{symbol}.sqlite"
        if not derived.exists():
            return None
        other = sqlite3.connect(derived.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        try:
            row = other.execute(
                "SELECT MAX(ts) FROM periods WHERE timeframe=?", (timeframe,)
            ).fetchone()
            return None if not row or row[0] is None else str(row[0])
        finally:
            other.close()
    finally:
        conn.close()


def _daily_gaps(symbol: str) -> dict:
    daily = load_sqlite_daily(symbol)
    evidence = load_evidence()
    market = market_for(symbol)
    present = {pd.Timestamp(stamp).date() for stamp in daily.index}
    start = min(present)
    end = max(present)
    confirmed = []
    unknown = []
    closed = []
    day = start
    while day <= end:
        if day not in present:
            status = session_for(evidence, market, day)["status"]
            if status == "open":
                confirmed.append(day.isoformat())
            elif status == "closed":
                closed.append(day.isoformat())
            else:
                unknown.append(day.isoformat())
        day += timedelta(days=1)
    return {
        "confirmed_gaps": confirmed,
        "unknown_gaps": unknown,
        "scheduled_closed": closed,
        "duplicates": int(daily.index.duplicated().sum()),
    }


def inventory_row(symbol: str, timeframe: str) -> dict:
    closed = load_chart_frame(symbol, timeframe)
    saved = _saved_tail(symbol, timeframe)
    bad = bad_ohlc_dates(closed)
    source_bad = int(closed["bad_source_bars"].sum()) if "bad_source_bars" in closed.columns else 0
    volume_zero = int((closed["volume"] <= 0).sum()) if "volume" in closed.columns else None
    gaps = _daily_gaps(symbol) if timeframe == "D" else {
        "confirmed_gaps": [],
        "unknown_gaps": [],
        "scheduled_closed": [],
        "duplicates": int(closed.index.duplicated().sum()),
        "note": "Пропуски производного ряда следуют исходным свечам и политике закрытия.",
    }
    quality = "ok"
    if bad or source_bad:
        quality = "ohlc_or_source_quality"
    elif gaps.get("confirmed_gaps"):
        quality = "confirmed_gap"
    elif gaps.get("unknown_gaps"):
        quality = "unknown_gap"
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "source": SOURCE[timeframe],
        "first_closed": None if closed.empty else str(closed.index[0]),
        "last_saved": saved,
        "last_closed": None if closed.empty else str(closed.index[-1]),
        "closed_bars": int(len(closed)),
        "bad_ohlc_dates": bad,
        "bad_source_bars": source_bad,
        "confirmed_gaps": gaps.get("confirmed_gaps", [])[:20],
        "unknown_gaps": gaps.get("unknown_gaps", [])[:20],
        "confirmed_gap_count": len(gaps.get("confirmed_gaps", [])),
        "unknown_gap_count": len(gaps.get("unknown_gaps", [])),
        "scheduled_closed_count": len(gaps.get("scheduled_closed", [])),
        "volume_zero_bars": volume_zero,
        "volume_available": bool(volume_zero is not None and volume_zero < len(closed)),
        "data_slice_id": None if closed.empty else data_slice_id(closed),
        "quality_status": quality,
        "technical_availability": not closed.empty,
        "model_sufficiency": "не оценивается на этапе 2",
        "timezone": DATA_TIMEZONE,
        "duplicates": gaps.get("duplicates", 0),
    }


def main() -> None:
    rows = [inventory_row(symbol, timeframe) for symbol in ACTIVE_SYMBOLS for timeframe in TIMEFRAMES]
    report = {
        "symbols": list(ACTIVE_SYMBOLS),
        "timeframes": list(TIMEFRAMES),
        "rows": rows,
        "note": "Техническая доступность ряда не равна достаточности для доказательства волновой модели.",
    }
    out = ROOT / "docs" / "ELLIOTT_STAGE2_INVENTORY.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(out), "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
