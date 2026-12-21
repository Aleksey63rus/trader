from types import SimpleNamespace

import pandas as pd

from web.wave_points import describe_wave_points


def test_daily_extremum_is_available_after_its_confirming_day():
    frame = pd.DataFrame({"close": [1, 2, 1]}, index=pd.to_datetime(["2026-11-06", "2026-11-07", "2026-11-08"]))
    count = SimpleNamespace(role="primary", points=[{"idx": 0, "timestamp": "2026-11-06", "confirmed_idx": 2, "price": 1, "kind": "LOW"}])
    point = describe_wave_points([count], frame, "D")[0]["points"][0]
    assert point["extremum_at"] == "2026-11-06"
    assert point["earliest_confirmation_at"] == "2026-11-09 00:00:00"


def test_short_intraday_bar_uses_its_actual_confirmation_not_its_start():
    index = pd.to_datetime(["2026-12-05 09:00", "2026-12-05 12:00"])
    frame = pd.DataFrame({"close": [1, 2], "confirmed_at": pd.to_datetime(["2026-12-05 12:00", "2026-12-06 00:00"])}, index=index)
    count = SimpleNamespace(role="primary", points=[{"idx": 0, "timestamp": str(index[0]), "confirmed_idx": 1}])
    point = describe_wave_points([count], frame, "4H")[0]["points"][0]
    assert point["earliest_confirmation_at"] == "2026-12-06 00:00:00"


def test_missing_future_or_mismatched_point_remains_unconfirmed():
    frame = pd.DataFrame({"close": [1, 2]}, index=pd.to_datetime(["2026-12-04", "2026-12-05"]))
    count = SimpleNamespace(role="primary", points=[
        {"idx": 0, "timestamp": "2026-12-04", "confirmed_idx": 2},
        {"idx": 0, "timestamp": "2026-12-03", "confirmed_idx": 1},
        {"idx": 1, "timestamp": "2026-12-05", "confirmed_idx": 0},
    ])
    assert all(p["earliest_confirmation_at"] is None for p in describe_wave_points([count], frame, "D")[0]["points"])
