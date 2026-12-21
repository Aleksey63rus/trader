"""Сверяет производные свечи с каждым исходным часом, не изменяя базы."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from analysis.history import ROOT, bad_ohlc_dates, market_db_path
from analysis.market_periods import HOUR_POLICY, WEEK_POLICY, aggregate_hours, calendar_weeks, moscow_now
from analysis.ohlcv_snapshot import read_timeframe, snapshot_record
from research.run_stage_e1 import TICKERS


def audit_symbol(symbol: str, cutoff: pd.Timestamp) -> dict:
    path = market_db_path(symbol)
    hourly = read_timeframe(path, "1H")
    daily = read_timeframe(path, "D")
    eligible = hourly.loc[hourly.index + pd.Timedelta(hours=1) <= cutoff]
    result = {"symbol": symbol, "hourly_snapshot": snapshot_record(path, symbol, "1H", hourly),
              "daily_snapshot": snapshot_record(path, symbol, "D", daily),
              "hourly_sources": {str(key): int(value) for key, value in hourly["source"].value_counts(dropna=False).items()},
              "bad_daily_ohlc_dates": bad_ohlc_dates(daily), "periods": {}, "problems": []}
    for size in (2, 4):
        grouped = aggregate_hours(hourly, size, cutoff=cutoff)
        if grouped.empty and eligible.empty:
            continue
        positions = grouped.index.searchsorted(eligible.index, side="right") - 1
        covered = positions >= 0
        if covered.any():
            covered[covered] &= eligible.index[covered] < pd.DatetimeIndex(grouped["period_end"].iloc[positions[covered]])
        uncovered = int((~covered).sum())
        if uncovered:
            # Недавно начавшаяся последняя группа может ещё формироваться.
            result["problems"].append(f"{size}H: без подтверждённой группы часов: {uncovered}")
            continue
        raw = eligible.copy()
        raw["_group"] = positions
        expected = raw.groupby("_group", sort=True).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"), count=("volume", "size"),
        )
        ok = len(expected) == len(grouped) and np.array_equal(expected["count"].to_numpy(), grouped["source_hours"].to_numpy())
        for column in ("open", "high", "low", "close", "volume"):
            ok = ok and np.allclose(expected[column].to_numpy(dtype=float), grouped[column].to_numpy(dtype=float),
                                     rtol=1e-12, atol=1e-8)
        if not ok:
            result["problems"].append(f"{size}H: состав, цены или объём не совпадают с исходными часами")
        result["periods"][f"{size}H"] = {"bars": len(grouped), "source_hours": int(grouped.source_hours.sum()),
                                            "shortened_bars": int(grouped.shortened.sum()), "matches_source": bool(ok)}
    weeks = calendar_weeks(daily.loc[daily.index.normalize() + pd.Timedelta(days=1) <= cutoff])
    closed = daily.loc[daily.index.normalize() <= weeks.index[-1]] if len(weeks) else daily.iloc[:0]
    labels = closed.index.to_period("W-SUN").end_time.normalize()
    expected_weeks = closed.groupby(labels).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    weekly_ok = expected_weeks.index.equals(weeks.index)
    for column in ("open", "high", "low", "close", "volume"):
        weekly_ok = weekly_ok and np.allclose(expected_weeks[column].to_numpy(dtype=float), weeks[column].to_numpy(dtype=float),
                                              rtol=1e-12, atol=1e-8)
    if not weekly_ok:
        result["problems"].append("Недели: состав, цены или объём не совпадают с дневными свечами")
    result["periods"]["W"] = {"bars": len(weeks), "matches_source": bool(weekly_ok)}
    return result


def main() -> None:
    cutoff = moscow_now()
    rows = []
    for symbol in TICKERS:
        try:
            row = audit_symbol(symbol, cutoff)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row = {"symbol": symbol, "problems": [f"Аудит не выполнен: {exc}"]}
        rows.append(row)
        print(symbol, "ошибок:", len(row["problems"]), flush=True)
    result = {"cutoff_moscow": str(cutoff), "hour_policy": HOUR_POLICY, "week_policy": WEEK_POLICY,
              "note": "Проверена сборка, а не полнота источника, корректность биржевых котировок или точность прогноза.",
              "symbols": rows}
    folder = ROOT / "research" / "period_audit_v2"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8] + ".json")
    with destination.open("x", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    print("Отчёт:", destination, flush=True)
    if any(row["problems"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
