"""Границы дневных разметок и обрыв истории при нарушении правил."""
from copy import deepcopy

import pandas as pd
import pytest

from analysis.models import WaveCount
from analysis.search_trace import rank_id
from config import LOOKBACK
from research.stage3_followup import compare_queue
from web import wave_review as review


@pytest.fixture
def daily():
    return pd.DataFrame(
        {"open": 11., "high": 14., "low": 10., "close": 12., "volume": 100.},
        index=pd.date_range("2026-05-01", periods=48, name="ts"),
    )


def wave(history, i, *, role="primary", pattern="zigzag", timeframe="D"):
    points = []
    for j in range(i, i + 4):
        high = j % 2 == 1
        points.append({"idx": j, "kind": "HIGH" if high else "LOW", "confirmed_idx": j + LOOKBACK,
                       "price": 14. if high else 10., "timestamp": str(history.index[j])})
    return WaveCount("SBER", timeframe, "intermediate", pattern, "complete",
                     "DOWN" if i % 2 else "UP", points=points, role=role,
                     current_wave="C", current_wave_status="complete", checklist_verdict="open")


def test_daily_tail_and_rank_use_real_bars_and_verified_order(daily):
    daily = daily.drop(daily.index[[5, 8, 21]])
    counts = [wave(daily, 3), wave(daily, 15, role="alternate"), wave(daily, 21, role="alternate")]
    saved = deepcopy(counts)
    ids = list(map(rank_id, counts))
    report = {"rank_final_steps": [{"stage": "чек-лист", "order": ids[::-1]},
                                   {"stage": "гармония", "order": ids}, {"stage": "итог", "order": ids}]}
    result = review.daily_comparison(counts, daily, report)
    assert result["fresher_slot"] == result["before_harmony"] == 2
    assert result["rows"][0]["tail"] == len(daily) - 7
    assert result["rows"][2]["confirmed"] == str(daily.index[24 + LOOKBACK].date())
    assert counts == saved
    report["rank_final_steps"][-1]["order"] = ids[::-1]
    assert review.daily_comparison(counts, daily, report)["before_harmony"] is None
    assert review.daily_comparison(counts, daily, None)["before_harmony"] is None
    assert review.daily_comparison(counts[:1], daily, None)["fresher_slot"] is None
    assert review.daily_comparison([wave(daily, 3, timeframe="W")], daily, None) is None
    assert review.daily_comparison([], daily, None) is None


@pytest.mark.parametrize("bad", [{"confirmed_idx": 48}, {"confirmed_idx": None}, {"idx": 100},
                                 {"timestamp": "2026-03-09"}, {"price": 11}, {"price": float("nan")},
                                 {"kind": "HIGH"}, {"confirmed_idx": 6}])
def test_invalid_data_cannot_hide_a_gap_or_offer_a_newer_count(daily, bad):
    current, earlier = wave(daily, 9), wave(daily, 6)
    earlier.points[0].update(bad)
    assert review.daily_comparison([earlier], daily, None) is None
    result = review.review_links([current], [[earlier]], daily)[0]
    assert not result and "Разрыв" in result.stop
    assert "10.05.2026" in review.history_note(result)


def test_check_on_copy_stops_at_first_failure_without_skipping_over_it(daily, monkeypatch):
    called = []

    def inspect(c, fine, frame, atr):
        start = c.points[0]["idx"]
        called.append(start)
        c.rule_results = [{"rule": "c_internal", "result": "FAIL" if start == 3 else "UNKNOWN"}]
        assert frame["datetime"].iloc[-1] == daily.index[-1]

    monkeypatch.setattr(review, "_refresh_structure", inspect)
    monkeypatch.setattr(review, "apply_checklist", lambda c: c)
    monkeypatch.setattr(review, "_complete", lambda c: True)
    main, good, broken, older = (wave(daily, i) for i in (9, 6, 3, 0))
    source = [good, broken, older]
    original = deepcopy(source)
    chains = review.review_links([main, good], [source, [broken, older]], daily)
    assert len(chains[0]) == 1 and chains[0][0] is not good
    assert chains[0][0].rule_results[0]["result"] == "UNKNOWN"
    assert source == original and called == [6, 3]
    assert not chains[1] and "строение волны C" in chains[1].stop
    notes = review.history_notes(chains, chains[1], daily.index[0])
    assert "07.05.2026" in notes["previous_waves"] and "Разрыв" in notes["higher_previous"]


def test_other_symbols_and_bad_junctions_are_not_joined(daily):
    main = wave(daily, 12)
    previous = wave(daily, 9)
    previous.symbol = "GAZP"
    assert review.daily_comparison([main, previous], daily, None) is None
    result = review.review_links([main, main], [[previous], [wave(daily, 8)]], daily)
    assert all(not chain for chain in result)
    assert "инструмент" in result[0].stop and "не совпадают" in result[1].stop
    assert review.review_links([main], [[]], daily) == [[]]


def test_queue_comparison_is_bounded_and_does_not_change_working_models(daily):
    active = [wave(daily, 12, pattern="impulse") for _ in range(6)]
    candidates = active + [wave(daily, 12), wave(daily, 9), wave(daily, 12, pattern="regular_flat")]
    candidates[5].pattern = "triangle"
    candidates[-1].overlap_exception = True
    original = deepcopy(candidates)
    queues = {1: "основная", 2: "последняя точка", 3: "последняя точка", 4: "последняя точка",
              5: "последняя точка", 6: "недавний импульс"}
    old, new = compare_queue(candidates, queues, active[0].points[-1])
    assert old == [2, 3, 4, 5] and new == [2, 3, 4, 7]
    assert candidates == original and len(set(new)) == len(old)
    assert compare_queue(candidates, queues, None) == (old, old)
