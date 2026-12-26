"""Проверка качества и агрегации трёх рабочих рядов. Цены не исправляет."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from analysis.chart_history import load_chart_frame
from analysis.contour import ACTIVE_SYMBOLS
from analysis.history import bad_ohlc_dates, load_sqlite_daily, market_db_path
from analysis.market_periods import aggregate_hours, calendar_weeks

ROOT = Path(__file__).resolve().parents[1]


def _read(symbol: str, timeframe: str) -> pd.DataFrame:
    path = market_db_path(symbol)
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        frame = pd.read_sql_query(
            "SELECT ts, open, high, low, close, volume, value, source FROM candles WHERE timeframe=? ORDER BY ts",
            conn,
            params=(timeframe,),
        )
    finally:
        conn.close()
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame.set_index("ts")


def daily_vs_hours(symbol: str) -> list[dict]:
    daily = _read(symbol, "D")
    hourly = _read(symbol, "1H")
    rows = []
    for stamp, bar in daily.iterrows():
        day = pd.Timestamp(stamp).normalize()
        hours = hourly.loc[(hourly.index >= day) & (hourly.index < day + pd.Timedelta(days=1))]
        if hours.empty:
            continue
        aggregated = {
            "open": float(hours["open"].iloc[0]),
            "high": float(hours["high"].max()),
            "low": float(hours["low"].min()),
            "close": float(hours["close"].iloc[-1]),
            "volume": float(hours["volume"].sum()),
        }
        diffs = {
            key: {"daily": float(bar[key]), "hours": aggregated[key]}
            for key in ("open", "high", "low", "close", "volume")
            if abs(float(bar[key]) - aggregated[key]) > 1e-8
        }
        if diffs:
            rows.append({
                "date": str(day.date()),
                "hour_bars": int(len(hours)),
                "first_hour": str(hours.index[0]),
                "last_hour": str(hours.index[-1]),
                "differences": diffs,
            })
    return rows


def aggregation_check(symbol: str) -> dict:
    hourly = _read(symbol, "1H")
    daily = load_sqlite_daily(symbol)
    cutoff_h = hourly.index[-1] + pd.Timedelta(hours=1)
    cutoff_d = daily.index[-1].normalize() + pd.Timedelta(days=1)
    result = {}
    for size in (2, 4, 8):
        built = aggregate_hours(hourly, size, cutoff=cutoff_h)
        loaded = load_chart_frame(symbol, f"{size}H")
        shared = built.index.intersection(loaded.index)
        mismatch = 0
        for stamp in shared:
            left, right = built.loc[stamp], loaded.loc[stamp]
            if any(abs(float(left[field]) - float(right[field])) > 1e-8 for field in ("open", "high", "low", "close", "volume")):
                mismatch += 1
        closed_hours = hourly.loc[hourly.index + pd.Timedelta(hours=1) <= cutoff_h]
        result[f"{size}H"] = {
            "built": int(len(built)),
            "loaded": int(len(loaded)),
            "shared": int(len(shared)),
            "ohlcv_mismatch": mismatch,
            "source_hours_used": int(built["source_hours"].sum()),
            "closed_hours": int(len(closed_hours)),
            "unconfirmed_tail_hours": int(len(closed_hours) - int(built["source_hours"].sum())),
            "source_hours_once": int(built["source_hours"].sum()) <= int(len(closed_hours)),
        }
    weeks = calendar_weeks(daily, cutoff=cutoff_d)
    weekend_days = [str(stamp.date()) for stamp in daily.index if pd.Timestamp(stamp).day_of_week >= 5]
    weekend_in_weeks = 0
    for day in weekend_days:
        stamp = pd.Timestamp(day)
        week_end = stamp + pd.Timedelta(days=(6 - stamp.day_of_week) % 7)
        if week_end in weeks.index or any(abs((pd.Timestamp(idx) - week_end).days) == 0 for idx in weeks.index):
            weekend_in_weeks += 1
    result["W"] = {
        "closed_weeks": int(len(weeks)),
        "weekend_daily_bars": len(weekend_days),
        "weekend_days_kept_in_week": weekend_in_weeks,
        "bad_source_bars": int(weeks["bad_source_bars"].sum()) if "bad_source_bars" in weeks else 0,
    }
    monthly = load_chart_frame(symbol, "M")
    result["M"] = {
        "closed_months": int(len(monthly)),
        "bad_source_bars": int(monthly["bad_source_bars"].sum()) if "bad_source_bars" in monthly.columns else 0,
        "bad_ohlc_dates": bad_ohlc_dates(monthly),
    }
    result["D"] = {
        "bad_ohlc_dates": bad_ohlc_dates(daily),
        "duplicates": int(daily.index.duplicated().sum()),
        "volume_zero": int((daily["volume"] <= 0).sum()),
    }
    result["daily_vs_hours"] = daily_vs_hours(symbol)
    return result


def main() -> None:
    full = {symbol: aggregation_check(symbol) for symbol in ACTIVE_SYMBOLS}
    summary = {}
    for symbol, item in full.items():
        diffs = item["daily_vs_hours"]
        summary[symbol] = {
            "2H": item["2H"], "4H": item["4H"], "8H": item["8H"],
            "W": item["W"], "M": item["M"], "D": item["D"],
            "daily_vs_hours_count": len(diffs),
            "daily_vs_hours_ohlc": sum(1 for row in diffs if any(key in row["differences"] for key in ("open", "high", "low", "close"))),
            "daily_vs_hours_volume_only": sum(1 for row in diffs if "volume" in row["differences"] and not any(key in row["differences"] for key in ("open", "high", "low", "close"))),
            "daily_vs_hours_sample": diffs[:8],
            "note": "Расхождения дневной свечи ISS и суммы часов зафиксированы без подмены цены.",
        }
    out = ROOT / "docs" / "ELLIOTT_STAGE2_QUALITY.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "research" / "stage2_quality_full.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({symbol: {
        "daily_hour_diffs": summary[symbol]["daily_vs_hours_count"],
        "ohlc": summary[symbol]["daily_vs_hours_ohlc"],
        "week_bad": summary[symbol]["W"]["bad_source_bars"],
        "weekend_daily": summary[symbol]["W"]["weekend_daily_bars"],
        "hours_once": {tf: summary[symbol][tf]["source_hours_once"] for tf in ("2H", "4H", "8H")},
    } for symbol in ACTIVE_SYMBOLS}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
