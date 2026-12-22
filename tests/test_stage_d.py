"""Этап D: диагонали, MTF, MACD/AO и рекомендации без смены ранжирования."""
from __future__ import annotations

import pandas as pd

from analysis.corrections_te import evaluate_double_zigzag, evaluate_flat, evaluate_triangle
from analysis.count_engine import LAST_SEARCH, analyze
from analysis.diagonal_te import evaluate_diagonal, parent_role_result, search_diagonals
from analysis.impulse_te import evaluate_impulse
from analysis.models import WaveCount, guideline_score
from analysis.mtf import closed_htf_prefix, htf_alignment, weekly_from_daily
from analysis.oscillators import macd_line, oscillator_confirmation
from analysis.swing_detector import SwingPoint


def _sp(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def _leading_up() -> list[SwingPoint]:
    return [
        _sp(0, 100, "LOW"),
        _sp(10, 130, "HIGH"),
        _sp(20, 115, "LOW"),
        _sp(30, 140, "HIGH"),
        _sp(40, 128, "LOW"),
        _sp(50, 145, "HIGH"),
    ]


def _leading_down() -> list[SwingPoint]:
    return [
        _sp(0, 160, "HIGH"),
        _sp(10, 130, "LOW"),
        _sp(20, 145, "HIGH"),
        _sp(30, 120, "LOW"),
        _sp(40, 132, "HIGH"),
        _sp(50, 115, "LOW"),
    ]


def test_contracting_leading_and_mirror() -> None:
    up = evaluate_diagonal(_leading_up(), kind="leading", developing_tail=False)
    down = evaluate_diagonal(_leading_down(), kind="leading", developing_tail=False)
    assert up is not None and up.status == "complete" and up.pattern == "leading_diagonal"
    assert down is not None and down.status == "complete" and down.direction == "DOWN"
    assert "contracting" in up.position_evidence[0]
    assert any(item["rule"] == "w4_overlaps_w1" and item["result"] == "PASS" for item in up.rule_results)
    assert any(item["result"] == "UNKNOWN" for item in up.rule_results if item["rule"].endswith("_internal"))
    assert up.structure_confirmed is False


def test_overlap_is_required_and_broken_impulse_is_not_relabeled() -> None:
    from analysis.impulse_te import rank_counts, select_hypotheses

    no_overlap = _leading_up()
    no_overlap[4] = _sp(40, 132, "LOW")
    assert evaluate_diagonal(no_overlap, kind="leading", developing_tail=False).status == "invalid"
    impulse = evaluate_impulse(_leading_up(), _leading_up(), None, developing_tail=False)
    assert impulse is not None and impulse.pattern == "impulse" and impulse.overlap_exception is True
    assert select_hypotheses(rank_counts([impulse], 140.0)) == []


def test_expanding_ending_rejects_truncation_and_leading_has_no_truncation() -> None:
    expanding_points = [
        _sp(0, 100, "LOW"), _sp(10, 110, "HIGH"), _sp(20, 105, "LOW"),
        _sp(30, 125, "HIGH"), _sp(40, 108, "LOW"), _sp(50, 150, "HIGH"),
    ]
    expanding = evaluate_diagonal(expanding_points, kind="ending", developing_tail=False)
    assert expanding is not None and expanding.status == "complete"
    assert "expanding" in expanding.position_evidence[0]
    truncated = [
        _sp(0, 100, "LOW"), _sp(10, 140, "HIGH"), _sp(20, 120, "LOW"),
        _sp(30, 150, "HIGH"), _sp(40, 132, "LOW"), _sp(50, 145, "HIGH"),
    ]
    ending = evaluate_diagonal(truncated, kind="ending", developing_tail=False)
    leading = evaluate_diagonal(truncated, kind="leading", developing_tail=False)
    assert ending is not None and ending.status == "complete" and ending.truncated is True
    assert leading is not None and leading.status == "invalid"


def test_partial_diagonal_and_closed_bar_and_parent_role() -> None:
    partial = evaluate_diagonal(_leading_up()[:4], kind="leading", developing_tail=False)
    assert partial is not None and partial.status == "developing" and partial.current_wave == "4"
    points = _leading_up()[:3]
    close = [100.0] * 40
    for left, right in zip(points, points[1:]):
        span = right.idx - left.idx
        for step in range(span + 1):
            close[left.idx + step] = left.price + (right.price - left.price) * step / span
    close[21:] = [120.0] * 19
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    live = evaluate_diagonal(points, points, frame, kind="leading")
    assert live is not None and live.status == "developing"
    frame.loc[35, "low"] = 114.0
    broken = evaluate_diagonal(points, points, frame, kind="leading")
    assert broken is not None and broken.status == "invalid"
    frame.loc[39, "low"] = 120.0
    stayed = evaluate_diagonal(points, points, frame, kind="leading")
    assert stayed is not None and stayed.status == "invalid"
    assert parent_role_result("leading_diagonal", "1") == "PASS"
    assert parent_role_result("leading_diagonal", "5") == "FAIL"
    assert parent_role_result("ending_diagonal", "C") == "PASS"
    assert parent_role_result("ending_diagonal", "A") == "FAIL"


def test_diagonal_not_returned_by_impulse_search() -> None:
    found = search_diagonals(_leading_up(), None)
    assert any(item.pattern == "leading_diagonal" and item.status == "complete" for item in found)
    impulse = evaluate_impulse(_leading_up(), _leading_up(), None, developing_tail=False)
    assert impulse is not None and impulse.pattern == "impulse" and impulse.overlap_exception is True


def test_single_timeframe_keeps_htf_not_applicable() -> None:
    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    close = [100 + ((i % 8) - 4) * 3 for i in range(40)]
    frame = pd.DataFrame({"open": close, "high": [v + 1 for v in close], "low": [v - 1 for v in close], "close": close, "volume": 1.0}, index=idx)
    counts = analyze(frame, symbol="TEST")
    assert LAST_SEARCH.get("htf_bars") is None
    for count in counts:
        named = {item["name"]: item["result"] for item in count.guidelines_hit}
        if named:
            assert named["htf_alignment"] == "NOT_APPLICABLE"


def test_htf_uses_only_closed_bars_and_parent_role() -> None:
    daily = pd.date_range("2024-01-01", periods=20, freq="D")
    weekly = pd.DataFrame(
        {"open": [1, 1], "high": [2, 2], "low": [1, 1], "close": [2, 2], "volume": [1, 1]},
        index=pd.to_datetime(["2024-01-05", "2024-01-12"]),
    )
    closed = closed_htf_prefix(weekly, daily[8])
    assert list(closed.index) == [pd.Timestamp("2024-01-05")]
    htf = WaveCount("SBER", "W", "primary", "impulse", "developing", "UP", current_wave="2", current_wave_status="developing")
    htf.points = [
        {"idx": 0, "timestamp": "2024-01-05", "price": 100.0, "kind": "LOW"},
        {"idx": 1, "timestamp": "2024-02-02", "price": 140.0, "kind": "HIGH"},
    ]
    down = WaveCount("SBER", "D", "minor", "impulse", "developing", "DOWN", current_wave="3")
    down.points = [{"idx": 0, "timestamp": "2024-02-10", "price": 138.0, "kind": "HIGH"}]
    early = WaveCount("SBER", "D", "minor", "impulse", "developing", "DOWN", current_wave="3")
    early.points = [{"idx": 0, "timestamp": "2024-01-20", "price": 130.0, "kind": "HIGH"}]
    up = WaveCount("SBER", "D", "minor", "impulse", "developing", "UP", current_wave="3")
    up.points = [{"idx": 0, "timestamp": "2024-02-10", "price": 120.0, "kind": "LOW"}]
    triangle = WaveCount("SBER", "D", "minor", "triangle", "complete", "DOWN", current_wave="E")
    triangle.points = [{"idx": 0, "timestamp": "2024-02-10", "price": 138.0, "kind": "HIGH"}]
    assert htf_alignment(down, htf) == 1.0
    assert htf_alignment(early, htf) == 0.0
    assert htf_alignment(up, htf) == 0.0
    assert htf_alignment(triangle, htf) == 0.0
    assert htf_alignment(down, None) is None
    bare = WaveCount("SBER", "D", "minor", "impulse", "developing", "DOWN", current_wave="3")
    assert htf_alignment(bare, htf) is None


def test_oscillator_is_causal_and_unavailable_is_not_zero() -> None:
    close = pd.Series([100 + i * 0.2 for i in range(50)])
    full = macd_line(close)
    early = macd_line(close.iloc[:40])
    assert abs(float(full.iloc[39]) - float(early.iloc[39])) < 1e-9
    short = pd.DataFrame({"high": [1, 2], "low": [1, 1], "close": [1, 2]})
    assert oscillator_confirmation(short, [{"idx": 0}, {"idx": 0}, {"idx": 0}, {"idx": 1}], "UP") is None
    from analysis.oscillators import _in_cluster
    assert _in_cluster(100.0, [{"low": 99.0, "high": 101.0}]) is True
    assert _in_cluster(100.0, [{"low": 110.0, "high": 120.0}]) is False
    score, coverage = guideline_score([(0.30, None), (0.20, None), (0.15, None), (0.15, None), (0.10, None), (0.10, "NOT_APPLICABLE")])
    assert score is None and coverage == 0.0
    empty_score, empty_coverage = guideline_score([(0.10, "NOT_APPLICABLE")])
    assert empty_score is None and empty_coverage is None


def test_weekly_drops_unclosed_week() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    frame = pd.DataFrame({"open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 1}, index=idx)
    weekly = weekly_from_daily(frame)
    assert weekly.index[-1] <= idx[-1] or weekly.index[-1] == pd.Timestamp("2024-01-05")


def _leading_fine() -> tuple[list[SwingPoint], list[SwingPoint]]:
    fine = [
        _sp(0, 100, "LOW"), _sp(2, 112, "HIGH"), _sp(4, 106, "LOW"), _sp(6, 122, "HIGH"), _sp(8, 116, "LOW"), _sp(10, 130, "HIGH"),
        _sp(13, 122, "LOW"), _sp(16, 126, "HIGH"), _sp(20, 115, "LOW"),
        _sp(22, 126, "HIGH"), _sp(24, 121, "LOW"), _sp(26, 134, "HIGH"), _sp(28, 129, "LOW"), _sp(30, 140, "HIGH"),
        _sp(33, 133, "LOW"), _sp(36, 136, "HIGH"), _sp(40, 128, "LOW"),
        _sp(42, 134, "HIGH"), _sp(44, 131, "LOW"), _sp(46, 140, "HIGH"), _sp(48, 137, "LOW"), _sp(50, 145, "HIGH"),
    ]
    outer = [fine[0], fine[5], fine[8], fine[13], fine[16], fine[-1]]
    return outer, fine


def _ending_fine() -> tuple[list[SwingPoint], list[SwingPoint]]:
    fine = [
        _sp(0, 100, "LOW"), _sp(3, 114, "HIGH"), _sp(6, 108, "LOW"), _sp(10, 130, "HIGH"),
        _sp(13, 122, "LOW"), _sp(16, 126, "HIGH"), _sp(20, 115, "LOW"),
        _sp(23, 128, "HIGH"), _sp(26, 122, "LOW"), _sp(30, 140, "HIGH"),
        _sp(33, 133, "LOW"), _sp(36, 136, "HIGH"), _sp(40, 128, "LOW"),
        _sp(43, 136, "HIGH"), _sp(46, 132, "LOW"), _sp(50, 145, "HIGH"),
    ]
    outer = [fine[0], fine[3], fine[6], fine[9], fine[12], fine[15]]
    return outer, fine


def test_confirmed_diagonals_and_rejected_leading_sequence() -> None:
    outer, fine = _leading_fine()
    leading = evaluate_diagonal(outer, outer, None, kind="leading", fine_swings=fine, developing_tail=False)
    assert leading is not None and leading.structure_confirmed is True
    ending_outer, ending_fine = _ending_fine()
    ending = evaluate_diagonal(ending_outer, ending_outer, None, kind="ending", fine_swings=ending_fine, developing_tail=False)
    assert ending is not None and ending.structure_confirmed is True
    leading_zigzag = evaluate_diagonal(ending_outer, ending_outer, None, kind="leading", fine_swings=ending_fine, developing_tail=False)
    assert leading_zigzag is not None
    assert any(item["rule"] == "leading_internal_sequence" and item["result"] == "PASS" for item in leading_zigzag.rule_results)
    from analysis.diagonal_te import _LEADING_SEQUENCES

    assert ("3", "3", "3") in _LEADING_SEQUENCES
    assert ("3", "5", "3") not in _LEADING_SEQUENCES


def test_diagonal_wave_end_must_be_the_interval_extreme() -> None:
    points = _leading_up()
    index = pd.date_range("2024-01-01", periods=51, freq="D")
    highs = [120.0] * 51
    lows = [120.0] * 51
    bounds = ((100.0, 130.0), (115.0, 130.0), (115.0, 140.0), (128.0, 140.0), (128.0, 145.0))
    for wave_no, (low, high) in enumerate(bounds):
        start = points[wave_no].idx
        end = points[wave_no + 1].idx
        for idx in range(start, end + 1):
            lows[idx] = low
            highs[idx] = high
    lows[35] = 110.0
    frame = pd.DataFrame(
        {"open": 120.0, "high": highs, "low": lows, "close": 120.0, "volume": 1.0},
        index=index,
    )
    checked = evaluate_diagonal(points, points, frame, kind="leading", developing_tail=False)
    assert checked is not None and checked.status == "invalid"
    assert any(item["rule"] == "w4_end_extreme" and item["result"] == "FAIL" for item in checked.rule_results)
    from analysis.te_checklist import evaluate_checklist

    labeled = evaluate_diagonal(points, kind="leading", developing_tail=False)
    assert labeled is not None
    labeled.points[4]["price"] = 132.0
    result = evaluate_checklist(labeled)
    overlap = next(item for item in result["items"] if "зону 1" in item["label"])
    assert overlap["result"] == "FAIL"


def test_touch_counts_as_overlap_for_impulse_and_diagonal() -> None:
    points = _leading_up()
    points[4] = _sp(40, 130, "LOW")
    diagonal = evaluate_diagonal(points, kind="leading", developing_tail=False)
    impulse = evaluate_impulse(points, points, None, developing_tail=False)
    assert diagonal is not None and any(item["rule"] == "w4_overlaps_w1" and item["result"] == "PASS" for item in diagonal.rule_results)
    assert impulse is not None and impulse.overlap_exception is True


def test_ending_contracting_uses_the_same_length_rules() -> None:
    count = evaluate_diagonal(_leading_up(), kind="ending", developing_tail=False)
    assert count is not None and count.status == "complete"
    assert any(item["rule"] == "shape" and item["result"] == "PASS" for item in count.rule_results)
    assert "contracting" in count.position_evidence[0]


def test_short_holiday_week_stays_closed_until_friday() -> None:
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    frame = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 1.0}, index=idx)
    weekly = weekly_from_daily(frame)
    assert weekly.empty


def test_ao_prefix_matches_full_series() -> None:
    from analysis.oscillators import awesome_oscillator

    frame = pd.DataFrame({
        "high": [100 + i * 0.3 for i in range(50)],
        "low": [99 + i * 0.3 for i in range(50)],
        "close": [99.5 + i * 0.3 for i in range(50)],
    })
    full = awesome_oscillator(frame)
    early = awesome_oscillator(frame.iloc[:40])
    assert abs(float(full.iloc[39]) - float(early.iloc[39])) < 1e-9


def test_same_correction_family_does_not_invalidate_impulse() -> None:
    points = [
        _sp(0, 100, "LOW"), _sp(10, 130, "HIGH"), _sp(20, 115, "LOW"),
        _sp(30, 160, "HIGH"), _sp(40, 140, "LOW"), _sp(50, 175, "HIGH"),
    ]
    count = evaluate_impulse(points, points, None, developing_tail=False)
    assert count is not None and count.status == "complete"
    assert all(item["result"] != "FAIL" for item in count.rule_results if not item["rule"].endswith("_internal"))


def test_remaining_correction_shapes() -> None:
    mirror = evaluate_double_zigzag([
        _sp(0, 100, "LOW"), _sp(10, 140, "HIGH"), _sp(20, 120, "LOW"), _sp(30, 160, "HIGH"),
    ])
    partial = evaluate_double_zigzag([_sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH")])
    assert mirror is not None and mirror.direction == "UP" and mirror.status == "complete"
    assert partial is not None and partial.status == "developing"
    expanded = evaluate_flat([_sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH")])
    running = evaluate_flat([
        _sp(0, 100, "LOW"), _sp(10, 120, "HIGH"), _sp(20, 95, "LOW"), _sp(30, 115, "HIGH"),
    ])
    assert expanded is not None and expanded.status == "developing"
    assert running is not None and running.pattern == "running_flat" and running.direction == "UP"
    broken_triangle = evaluate_triangle([
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 170, "HIGH"),
        _sp(30, 150, "LOW"), _sp(40, 155, "HIGH"), _sp(50, 148, "LOW"),
    ], atr=2)
    assert broken_triangle is None or broken_triangle.status != "complete" or "symmetric" not in broken_triangle.position_evidence[0]
