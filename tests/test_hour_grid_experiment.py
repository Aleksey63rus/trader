import pandas as pd

from analysis.market_periods import aggregate_hours
from research.compare_hour_grids import fixed_four_hour_slots


def candles(times):
    values = list(range(1, len(times) + 1))
    return pd.DataFrame({"open": values, "high": [v + 1 for v in values], "low": [v - .5 for v in values],
                         "close": values, "volume": values, "value": values}, index=pd.to_datetime(times))


def test_fixed_slots_are_distinct_but_neither_drops_nor_invents_hours():
    frame = candles(["2026-12-05 09:00", "2026-12-05 10:00", "2026-12-05 11:00",
                     "2026-12-05 12:00", "2026-12-05 13:00", "2026-12-05 14:00"])
    cutoff = pd.Timestamp("2026-12-06 00:00")
    current = aggregate_hours(frame, 4, cutoff=cutoff)
    fixed = fixed_four_hour_slots(frame, cutoff=cutoff)
    assert current.source_hours.tolist() == [4, 2]
    assert fixed.source_hours.tolist() == [3, 3]
    assert fixed.source_hours.sum() == current.source_hours.sum() == len(frame)
    assert fixed.volume.sum() == current.volume.sum() == frame.volume.sum()


def test_fixed_slots_neither_cross_gaps_nor_use_the_future():
    frame = candles(["2026-12-05 09:00", "2026-12-05 10:00", "2026-12-05 12:00"])
    cutoff = pd.Timestamp("2026-12-05 12:30")
    assert fixed_four_hour_slots(frame, cutoff=cutoff).empty
    before = fixed_four_hour_slots(frame, cutoff=pd.Timestamp("2026-12-05 13:00"))
    assert before.source_hours.tolist() == [2]
    frame.loc[pd.Timestamp("2026-12-05 12:00"), "high"] = 999
    after = fixed_four_hour_slots(frame, cutoff=pd.Timestamp("2026-12-05 13:00"))
    pd.testing.assert_frame_equal(before, after)
