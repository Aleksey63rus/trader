"""Изолированно сравнить две сборки 4H без изменения рабочего графика и баз."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from analysis.count_engine import analyze
from analysis.history import market_db_path
from analysis.market_periods import HOUR_POLICY, aggregate_hours
from analysis.ohlcv_snapshot import read_timeframe, snapshot_record

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = pd.Timestamp("2026-12-19 00:00:00")
MODEL_START = pd.Timestamp("2026-01-01")
SYMBOLS = ("SAGO", "SBER", "X5")


def fixed_four_hour_slots(hourly: pd.DataFrame, *, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Эксперимент: блоки от 00:00, без склейки разрывов или создания часов."""
    frame = hourly.sort_index().copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None:
        raise ValueError("Нужно московское время без часового пояса")
    frame = frame.loc[frame.index + pd.Timedelta(hours=1) <= cutoff].copy()
    if frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "value",
                                     "source_hours", "period_end", "confirmed_at", "shortened"])
    if frame.index.has_duplicates or (frame.index.to_series().diff().dropna() < pd.Timedelta(hours=1)).any():
        raise ValueError("Часовые свечи повторяются или перекрываются")
    stamps = frame.index.to_series(index=frame.index)
    slots = stamps.dt.floor("4h")
    breaks = stamps.diff().ne(pd.Timedelta(hours=1)) | slots.ne(slots.shift())
    groups = frame.assign(_stamp=frame.index).groupby(breaks.cumsum(), sort=False)
    result = groups.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                        close=("close", "last"), volume=("volume", "sum"), value=("value", "sum"),
                        source_hours=("_stamp", "size"), ts=("_stamp", "first"), last=("_stamp", "last"),
                        _value_count=("value", "count"))
    result.loc[result["_value_count"] != result["source_hours"], "value"] = np.nan
    result["period_end"] = result["last"] + pd.Timedelta(hours=1)
    result["shortened"] = result["source_hours"] < 4
    day_end = result["last"].dt.normalize() + pd.Timedelta(days=1)
    next_closed = result["ts"].shift(-1) + pd.Timedelta(hours=1)
    result["confirmed_at"] = result["period_end"].where(
        ~result["shortened"], pd.concat([day_end, next_closed], axis=1).min(axis=1)
    )
    result = result.loc[result["confirmed_at"] <= cutoff].drop(columns=["last", "_value_count"])
    return result.set_index("ts")


def _model(frame: pd.DataFrame, symbol: str) -> dict:
    sample = frame.loc[frame.index >= MODEL_START]
    start = time.perf_counter()
    counts = analyze(sample, symbol=symbol, timeframe="4H", degree="minor", use_cache=False)
    primary = counts[0] if counts else None
    return {"start": str(sample.index[0]) if len(sample) else None,
            "end": str(sample.index[-1]) if len(sample) else None, "bars": len(sample),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "primary": None if primary is None else {
                "pattern": primary.pattern, "direction": primary.direction, "status": primary.status,
                "current_wave": primary.current_wave, "structure_confirmed": primary.structure_confirmed,
                "points": [{"timestamp": str(p.get("timestamp")), "price": p.get("price"),
                            "kind": p.get("kind")} for p in primary.points]}}


def compare(symbol: str) -> dict:
    path = market_db_path(symbol)
    raw = read_timeframe(path, "1H")
    frame = raw.loc[raw.index + pd.Timedelta(hours=1) <= CUTOFF]
    versions = {"current": aggregate_hours(frame, 4, cutoff=CUTOFF),
                "fixed_midnight_slots": fixed_four_hour_slots(frame, cutoff=CUTOFF)}
    result = {"symbol": symbol, "hourly_snapshot": snapshot_record(path, symbol, "1H", raw), "variants": {}}
    for name, bars in versions.items():
        included = int(bars["source_hours"].sum())
        volume_match = bool(np.isclose(bars["volume"].sum(), frame["volume"].sum(), rtol=1e-12, atol=1e-6))
        if included != len(frame) or not volume_match:
            raise ValueError(f"{symbol}: часть исходных часов или их объёма потеряна: {name}")
        result["variants"][name] = {"bars": len(bars), "shortened": int(bars["shortened"].sum()),
                                    "source_hours": included, "volume_matches": volume_match,
                                    "example_model": _model(bars, symbol)}
    return result


def main() -> None:
    rows = [compare(symbol) for symbol in SYMBOLS]
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "cutoff_moscow": str(CUTOFF),
              "current_policy": HOUR_POLICY, "experimental_policy": "four-hour-clock-slots-no-gap-fill-v1",
              "note": "Сравнение сборки и отдельных волновых разметок без старшего периода. "
                      "Начало примера: 1 января 2026 г.; это не проверка точности прогнозов. "
                      "Альтернативная сетка не подключена к рабочему графику.", "symbols": rows}
    folder = ROOT / "research" / "hour_grid_compare_v1"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8] + ".json")
    with destination.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2, allow_nan=False)
    for item in rows:
        a, b = item["variants"]["current"], item["variants"]["fixed_midnight_slots"]
        print(item["symbol"], "short:", a["shortened"], "/", a["bars"], "vs", b["shortened"], "/", b["bars"],
              "patterns:", a["example_model"]["primary"]["pattern"], b["example_model"]["primary"]["pattern"])
    print("Report:", destination)


if __name__ == "__main__":
    main()
