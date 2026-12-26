"""Временные характеристики ряда: закрытая свеча, хвост базы, проверка и расчёт."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from analysis.history import market_db_path
from analysis.market_periods import DATA_TIMEZONE, moscow_clock
from analysis.versions import current_versions


def _meta(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        return {str(key): str(value) for key, value in conn.execute("SELECT key, value FROM meta")}
    except sqlite3.Error:
        return {}
    finally:
        conn.close()


def _saved_tail(symbol: str, timeframe: str) -> tuple[str | None, float | None]:
    """Хвост сохранённого ряда выбранного интервала, без пересборки производных."""
    code = str(timeframe or "D").upper()
    path = market_db_path(symbol)
    if code in {"1H", "D"}:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        try:
            row = conn.execute(
                "SELECT ts, close FROM candles WHERE timeframe=? ORDER BY ts DESC LIMIT 1",
                (code,),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None, None
        return str(row[0]), float(row[1])
    derived = Path(__file__).resolve().parents[1] / "data" / "derived_periods" / f"{symbol}.sqlite"
    if derived.exists():
        conn = sqlite3.connect(derived.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        try:
            row = conn.execute(
                "SELECT ts, close FROM periods WHERE timeframe=? ORDER BY ts DESC LIMIT 1",
                (code,),
            ).fetchone()
        except sqlite3.Error:
            row = None
        finally:
            conn.close()
        if row:
            return str(row[0]), float(row[1])
    # Дневная свеча не является сохранённой свечой 2H/4H/8H/W/M.
    return None, None


def series_times(symbol: str, analysis_frame: pd.DataFrame | None = None, *, timeframe: str = "D") -> dict:
    """Последняя закрытая свеча анализа отделена от последней сохранённой цены."""
    path = market_db_path(symbol)
    meta = _meta(path)
    last_saved, last_saved_close = _saved_tail(symbol, timeframe)
    last_closed = None if analysis_frame is None or analysis_frame.empty else analysis_frame.index[-1]
    check_at = meta.get("last_source_check_at") or meta.get("retrieved")
    change_at = meta.get("last_data_change_at")
    return {
        "timezone": DATA_TIMEZONE,
        "timeframe": timeframe,
        "last_closed_candle": None if last_closed is None else str(pd.Timestamp(last_closed)),
        "last_saved_candle": last_saved,
        "last_saved_close": last_saved_close,
        "last_source_check_at": check_at,
        "last_data_change_at": change_at if change_at else None,
        "source_check_known": bool(meta.get("last_source_check_at")),
        "data_change_known": bool(change_at),
        "versions": current_versions(),
    }


def calculation_stamp(cached_at: str | None, *, from_cache: bool | None, now=None) -> dict:
    """Выдача из кэша не подменяет время первоначального расчёта."""
    served = str(moscow_clock(now))
    return {
        "calculated_at": cached_at,
        "served_at": served,
        "from_cache": from_cache,
        "calculation_time_known": bool(cached_at),
    }
