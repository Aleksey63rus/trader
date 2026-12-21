"""Сборка 2H не смешивает выходной день с соседним и не склеивает разрыв."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

_PATH = Path(__file__).resolve().parents[1] / "data" / "load_markets.py"
_SPEC = importlib.util.spec_from_file_location("load_markets", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_MODULE)
group_hours = _MODULE.group_hours


def test_two_hour_groups_stay_inside_one_day_and_keep_weekend(monkeypatch) -> None:
    monkeypatch.setattr(_MODULE, "moscow_now", lambda: pd.Timestamp("2026-12-20"))
    hourly = pd.DataFrame(
        {
            "ts": pd.to_datetime([
                "2026-12-11 10:00:00",
                "2026-12-11 11:00:00",
                "2026-12-11 14:00:00",
                "2026-12-12 10:00:00",
                "2026-12-12 11:00:00",
            ]),
            "open": [1, 2, 4, 10, 11],
            "high": [1.5, 2.5, 4.5, 10.5, 11.5],
            "low": [0.5, 1.5, 3.5, 9.5, 10.5],
            "close": [1.2, 2.2, 4.2, 10.2, 11.2],
            "volume": [1, 1, 1, 2, 2],
            "value": [10, 10, 10, 20, 20],
        }
    )
    grouped = group_hours(hourly, 2)
    assert len(grouped) == 3
    assert pd.Timestamp(grouped.iloc[0]["ts"]) == pd.Timestamp("2026-12-11 10:00:00")
    assert float(grouped.iloc[0]["volume"]) == 2
    assert pd.Timestamp(grouped.iloc[1]["ts"]) == pd.Timestamp("2026-12-11 14:00:00")
    assert bool(grouped.iloc[1]["shortened"])
    assert pd.Timestamp(grouped.iloc[2]["ts"]).date().isoformat() == "2026-12-12"
    assert float(grouped.iloc[2]["volume"]) == 4
