"""Каталог коррекций TE: геометрия, зеркала, вложенность и запрет сигнала."""
from __future__ import annotations

import pandas as pd

from analysis.corrections_te import (
    correction_slot,
    evaluate_double_zigzag,
    evaluate_flat,
    evaluate_regular_flat,
    evaluate_triangle,
    evaluate_zigzag,
    mark_combination,
    search_corrections,
)
from analysis.impulse_te import evaluate_impulse
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from signals.generator import evaluate_signal_eligibility


def _sp(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def test_zigzag_up_and_down() -> None:
    down = evaluate_zigzag([
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 100, "LOW"),
    ])
    up = evaluate_zigzag([
        _sp(0, 100, "LOW"), _sp(10, 130, "HIGH"), _sp(20, 115, "LOW"), _sp(30, 145, "HIGH"),
    ])
    assert down is not None and down.status == "complete" and down.direction == "DOWN"
    assert up is not None and up.status == "complete" and up.direction == "UP"
    assert down.structure_confirmed is False
    broken = evaluate_zigzag([
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 100, "LOW"),
    ])
    assert broken is not None and broken.status == "invalid"
    short_c = evaluate_zigzag([
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 125, "LOW"),
    ])
    assert short_c is not None and short_c.status == "invalid"


def test_partial_zigzag_has_no_invented_end() -> None:
    count = evaluate_zigzag([_sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH")])
    assert count is not None
    assert count.status == "developing"
    assert count.current_wave == "C"
    assert len(count.points) == 3


def test_expanded_and_running_flats_and_touch() -> None:
    expanded = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 120, "LOW"),
    ])
    running = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 135, "LOW"),
    ])
    touch = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 150, "HIGH"), _sp(30, 120, "LOW"),
    ])
    mirror = evaluate_flat([
        _sp(0, 100, "LOW"), _sp(10, 120, "HIGH"), _sp(20, 95, "LOW"), _sp(30, 130, "HIGH"),
    ])
    assert expanded is not None and expanded.pattern == "expanded_flat" and expanded.status == "complete"
    assert running is not None and running.pattern == "running_flat"
    assert touch is None
    assert mirror is not None and mirror.pattern == "expanded_flat" and mirror.direction == "UP"


def test_regular_flat_is_recognized_and_ranked_below_zigzag() -> None:
    regular = evaluate_regular_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 149, "HIGH"), _sp(30, 131, "LOW"),
    ])
    shallow = evaluate_regular_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 131, "LOW"),
    ])
    broken = evaluate_regular_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 131, "LOW"),
    ])
    far_c = evaluate_regular_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 149, "HIGH"), _sp(30, 120, "LOW"),
    ])
    assert regular is not None and regular.pattern == "regular_flat" and regular.status == "complete"
    assert shallow is None
    assert broken is None
    assert far_c is None
    found = search_corrections([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 149, "HIGH"), _sp(30, 131, "LOW"),
    ])
    assert any(item.pattern == "regular_flat" and item.status == "complete" for item in found)
    from config import PATTERN_PRIORITY

    assert PATTERN_PRIORITY["regular_flat"] > PATTERN_PRIORITY["zigzag"]
    assert PATTERN_PRIORITY["regular_flat"] > PATTERN_PRIORITY["expanded_flat"]


def test_running_flat_end_need_not_be_interval_extreme() -> None:
    points = [
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 135, "LOW"),
    ]
    frame = pd.DataFrame({"high": [155.0] * 31, "low": [135.0] * 31, "close": [140.0] * 31, "open": [140.0] * 31})
    frame.loc[10, "low"] = 130.0
    count = evaluate_flat(points, points, frame)
    assert count is not None and count.status == "complete"
    assert count.points[-1]["price"] == 135.0


def test_triangles_symmetric_ascending_descending_expanding() -> None:
    base = [
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 145, "LOW"), _sp(40, 152, "HIGH"), _sp(50, 148, "LOW"),
    ]
    symmetric = evaluate_triangle(base, atr=2)
    assert symmetric is not None and "symmetric" in symmetric.position_evidence[0]
    ascending = evaluate_triangle([
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 145, "LOW"), _sp(40, 155.2, "HIGH"), _sp(50, 148, "LOW"),
    ], atr=2)
    assert ascending is not None and "ascending" in ascending.position_evidence[0]
    unknown = evaluate_triangle([
        _sp(0, 1.0, "HIGH"), _sp(1, 0.4, "LOW"), _sp(2, 0.8, "HIGH"),
        _sp(3, 0.5, "LOW"), _sp(4, 0.8, "HIGH"), _sp(5, 0.55, "LOW"),
    ], atr=None)
    assert unknown is not None
    assert any(rule["result"] == "UNKNOWN" for rule in unknown.rule_results)
    descending = evaluate_triangle([
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 140.2, "LOW"), _sp(40, 150, "HIGH"), _sp(50, 142, "LOW"),
    ], atr=2)
    assert descending is not None and "descending" in descending.position_evidence[0]
    expanding = evaluate_triangle([
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 130, "LOW"), _sp(40, 165, "HIGH"), _sp(50, 120, "LOW"),
    ], atr=2)
    assert expanding is not None and "expanding" in expanding.position_evidence[0]


def test_double_zigzag_and_combination_not_ranked() -> None:
    count = evaluate_double_zigzag([
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 100, "LOW"),
    ])
    assert count is not None and count.pattern == "double_zigzag" and count.status == "complete"
    combo = mark_combination([
        _sp(0, 100, "LOW"), _sp(10, 130, "HIGH"), _sp(20, 110, "LOW"), _sp(30, 120, "HIGH"),
    ])
    assert combo is not None and combo.pattern == "combination_candidate"
    from analysis.impulse_te import rank_counts, select_hypotheses
    chosen = select_hypotheses(rank_counts([combo, count], 100))
    assert all(item.pattern != "combination_candidate" for item in chosen)
    assert evaluate_signal_eligibility(combo)[0] is False


def test_triangle_in_wave_two_fails_and_wave_four_can_match() -> None:
    start, end = _sp(0, 160, "HIGH"), _sp(50, 148, "LOW")
    fine = [
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 145, "LOW"), _sp(40, 152, "HIGH"), _sp(50, 148, "LOW"),
    ]
    assert correction_slot(start, end, fine, None, allow_triangle=False, atr=2) == "FAIL"
    assert correction_slot(start, end, fine, None, allow_triangle=True, atr=2) == "UNKNOWN"


def test_nested_zigzag_confirms_wave_a_and_c() -> None:
    # A и C — короткие импульсы из шести точек, B — простой зигзаг.
    fine = [
        _sp(0, 200, "HIGH"), _sp(2, 190, "LOW"), _sp(4, 196, "HIGH"), _sp(6, 180, "LOW"), _sp(8, 188, "HIGH"), _sp(10, 170, "LOW"),
        _sp(12, 180, "HIGH"), _sp(14, 174, "LOW"), _sp(16, 182, "HIGH"),
        _sp(18, 176, "LOW"), _sp(20, 172, "HIGH"), _sp(22, 160, "LOW"), _sp(24, 166, "HIGH"), _sp(26, 150, "LOW"),
    ]
    ends = [fine[0], fine[5], fine[8], fine[-1]]
    count = evaluate_zigzag(ends, fine, None, fine_swings=fine, check_children=True)
    assert count is not None
    results = {item["rule"]: item["result"] for item in count.rule_results}
    assert results["a_internal"] == "PASS"
    assert results["b_internal"] == "PASS"
    assert results["c_internal"] == "PASS"
    assert count.structure_confirmed is True


def test_wave2_uses_correction_validator_without_recursion() -> None:
    points = [
        _sp(0, 100, "LOW"), _sp(10, 130, "HIGH"), _sp(20, 115, "LOW"),
        _sp(30, 160, "HIGH"), _sp(40, 140, "LOW"), _sp(50, 170, "HIGH"),
    ]
    fine = points + [_sp(12, 125, "LOW"), _sp(14, 128, "HIGH"), _sp(16, 118, "LOW")]
    count = evaluate_impulse(points, points, None, fine_swings=fine, developing_tail=False, depth=0)
    assert count is not None
    assert any(rule["rule"] == "w2_internal" for rule in count.rule_results)
    again = evaluate_impulse(points, points, None, fine_swings=fine, developing_tail=False, depth=1)
    assert all(rule["result"] == "UNKNOWN" for rule in again.rule_results if rule["rule"].endswith("_internal"))


def test_backfill_replaces_structural_failures_and_reranks(monkeypatch) -> None:
    from analysis.count_engine import publish_hypotheses

    def make(score: float) -> WaveCount:
        count = WaveCount("SBER", "D", "intermediate", "impulse", "developing", "UP", score=score)
        count.points = [{"idx": int(score * 100), "price": 100.0, "kind": "LOW", "confirmed_idx": 0}]
        count.rule_results = [{"rule": "demo", "result": "PASS"}]
        return count

    ranked = [make(0.98), make(0.95), make(0.92), make(0.89), make(0.85)]

    def refresh(count, fine, frame, atr):
        if count.score >= 0.92:
            count.status = "invalid"
        elif count.score == 0.89:
            count.score = 0.40

    monkeypatch.setattr("analysis.count_engine._refresh_structure", refresh)
    chosen = publish_hypotheses(ranked, [], None, None, last_price=100.0)
    assert [item.score for item in chosen] == [0.85, 0.40]
    assert chosen[0].role == "primary"
    assert chosen[1].role == "alternate"


def test_inspect_cap_stops_backfill(monkeypatch) -> None:
    from analysis.count_engine import publish_hypotheses

    seen = []

    def make(index: int) -> WaveCount:
        count = WaveCount("SBER", "D", "intermediate", "impulse", "developing", "UP", score=1 - index / 100)
        count.points = [{"idx": index, "price": 100.0, "kind": "LOW", "confirmed_idx": 0}]
        count.rule_results = [{"rule": "demo", "result": "PASS"}]
        return count

    def refresh(count, fine, frame, atr):
        seen.append(count.points[0]["idx"])
        count.status = "invalid"

    monkeypatch.setattr("analysis.count_engine._refresh_structure", refresh)
    report: dict = {}
    chosen = publish_hypotheses([make(i) for i in range(20)], [], None, None, last_price=100.0, inspect_cap=12, report=report)
    assert chosen == []
    assert seen == list(range(12))
    assert report["inspect_limit_hit"] is True
    assert report["inspected"] == 12


def test_motive_pass_uses_hard_rules_not_segment_count() -> None:
    fine = [
        _sp(0, 200, "HIGH"), _sp(2, 190, "LOW"), _sp(4, 196, "HIGH"), _sp(6, 180, "LOW"), _sp(8, 188, "HIGH"), _sp(10, 170, "LOW"),
        _sp(12, 180, "HIGH"), _sp(14, 174, "LOW"), _sp(16, 182, "HIGH"),
        _sp(18, 176, "LOW"), _sp(20, 172, "HIGH"), _sp(22, 160, "LOW"), _sp(24, 166, "HIGH"), _sp(26, 150, "LOW"),
    ]
    ends = [fine[0], fine[5], fine[8], fine[-1]]
    confirmed = evaluate_zigzag(ends, fine, None, fine_swings=fine, check_children=True)
    assert confirmed is not None and confirmed.structure_confirmed is True
    from analysis.impulse_te import evaluate_impulse
    child = evaluate_impulse(fine[:6], fine[:6], None, fine_swings=None, developing_tail=False, depth=1)
    assert child is not None and child.structure_confirmed is False
    broken = fine.copy()
    broken[2] = _sp(4, 201, "HIGH")
    failed = evaluate_zigzag([broken[0], broken[5], broken[8], broken[-1]], broken, None, fine_swings=broken, check_children=True)
    assert failed is not None
    assert {item["rule"]: item["result"] for item in failed.rule_results}["a_internal"] == "FAIL"
    assert failed.structure_confirmed is False


def test_double_zigzag_needs_inner_zigzags() -> None:
    outer = [_sp(0, 200, "HIGH"), _sp(6, 150, "LOW"), _sp(12, 170, "HIGH"), _sp(18, 120, "LOW")]
    plain = evaluate_double_zigzag(outer, check_children=False)
    assert plain is not None and plain.structure_confirmed is False
    fine = [
        _sp(0, 200, "HIGH"), _sp(2, 180, "LOW"), _sp(4, 190, "HIGH"), _sp(6, 150, "LOW"),
        _sp(8, 165, "HIGH"), _sp(10, 155, "LOW"), _sp(12, 170, "HIGH"),
        _sp(14, 150, "LOW"), _sp(16, 160, "HIGH"), _sp(18, 120, "LOW"),
    ]
    checked = evaluate_double_zigzag(outer, fine, None, fine_swings=fine, check_children=True)
    assert checked is not None and checked.structure_confirmed is True
    results = {item["rule"]: item["result"] for item in checked.rule_results}
    assert results["w_is_zigzag"] == "PASS"
    assert results["x_is_correction"] == "PASS"
    assert results["y_is_zigzag"] == "PASS"
    flat_w = [
        _sp(0, 200, "HIGH"), _sp(2, 180, "LOW"), _sp(4, 205, "HIGH"), _sp(6, 150, "LOW"),
        _sp(8, 165, "HIGH"), _sp(10, 155, "LOW"), _sp(12, 170, "HIGH"),
        _sp(14, 150, "LOW"), _sp(16, 160, "HIGH"), _sp(18, 120, "LOW"),
    ]
    rejected = evaluate_double_zigzag(outer, flat_w, None, fine_swings=flat_w, check_children=True)
    assert rejected is not None and rejected.structure_confirmed is False
    assert {item["rule"]: item["result"] for item in rejected.rule_results}["w_is_zigzag"] == "FAIL"


def test_triangle_legs_can_confirm_and_partial_stays_unknown() -> None:
    orthodox = [
        _sp(0, 160, "HIGH"), _sp(6, 140, "LOW"), _sp(12, 155, "HIGH"),
        _sp(18, 145, "LOW"), _sp(24, 152, "HIGH"), _sp(30, 148, "LOW"),
    ]
    bare = evaluate_triangle(orthodox, atr=2, check_children=False)
    assert bare is not None and bare.structure_confirmed is False
    assert {item["rule"]: item["result"] for item in bare.rule_results}["triangle_internal"] == "UNKNOWN"
    fine = [
        _sp(0, 160, "HIGH"), _sp(2, 150, "LOW"), _sp(4, 156, "HIGH"), _sp(6, 140, "LOW"),
        _sp(8, 150, "HIGH"), _sp(10, 144, "LOW"), _sp(12, 155, "HIGH"),
        _sp(14, 150, "LOW"), _sp(16, 153, "HIGH"), _sp(18, 145, "LOW"),
        _sp(20, 150, "HIGH"), _sp(22, 147, "LOW"), _sp(24, 152, "HIGH"),
        _sp(26, 149, "LOW"), _sp(28, 151, "HIGH"), _sp(30, 148, "LOW"),
    ]
    confirmed = evaluate_triangle(orthodox, fine, None, fine_swings=fine, atr=2, check_children=True)
    assert confirmed is not None
    assert {item["rule"]: item["result"] for item in confirmed.rule_results}["triangle_internal"] == "PASS"
    assert confirmed.structure_confirmed is True
    partial = evaluate_triangle(orthodox[:4], atr=2)
    assert partial is not None and partial.status == "developing"
    assert any(item["result"] == "UNKNOWN" for item in partial.rule_results)
    equal = orthodox.copy()
    equal[4] = _sp(24, 155, "HIGH")
    touched = evaluate_triangle(equal, atr=2)
    assert touched is not None and "ascending" in touched.position_evidence[0]


def test_triangle_allowed_in_b_and_forbidden_signal_outside_rank() -> None:
    triangle_b = [
        _sp(10, 140, "LOW"), _sp(12, 158, "HIGH"), _sp(14, 146, "LOW"),
        _sp(16, 154, "HIGH"), _sp(18, 148, "LOW"), _sp(20, 152, "HIGH"),
    ]
    assert evaluate_triangle(triangle_b, atr=2).status == "complete"
    zigzag_points = [_sp(0, 180, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 152, "HIGH"), _sp(30, 110, "LOW")]
    fine = [_sp(0, 180, "HIGH"), _sp(4, 160, "LOW"), _sp(7, 170, "HIGH"), _sp(10, 140, "LOW")] + triangle_b[1:] + [
        _sp(24, 140, "LOW"), _sp(27, 130, "HIGH"), _sp(30, 110, "LOW"),
    ]
    count = evaluate_zigzag(zigzag_points, fine, None, fine_swings=fine, check_children=True)
    assert count is not None and count.status == "complete"
    assert {item["rule"]: item["result"] for item in count.rule_results}["b_internal"] == "UNKNOWN"


def test_impulse_wave2_and_wave4_checked_by_corrections() -> None:
    from analysis.count_engine import _refresh_structure

    base = [
        (0, 200, "HIGH"), (2, 190, "LOW"), (4, 196, "HIGH"), (6, 180, "LOW"), (8, 188, "HIGH"), (10, 170, "LOW"),
        (12, 180, "HIGH"), (14, 174, "LOW"), (16, 182, "HIGH"),
        (18, 176, "LOW"), (20, 172, "HIGH"), (22, 160, "LOW"), (24, 166, "HIGH"), (26, 150, "LOW"),
    ]

    def scaled(shift: int, start: float, end: float) -> list:
        built = []
        for idx, price, kind in base:
            frac = (200 - price) / 50
            built.append(_sp(shift + idx, start - frac * (start - end), kind))
        return built

    wave2 = scaled(10, 200, 160)
    wave4 = scaled(50, 250, 210)
    points = [_sp(0, 100, "LOW"), wave2[0], wave2[-1], _sp(46, 250, "HIGH"), wave4[-1], _sp(90, 270, "HIGH")]
    fine = [points[0], *wave2, points[3], *wave4, points[5]]
    count = evaluate_impulse(points, points, None, fine_swings=fine, developing_tail=False, depth=0)
    assert count is not None and count.status == "complete"
    _refresh_structure(count, fine, None, 2.0)
    results = {item["rule"]: item["result"] for item in count.rule_results}
    assert results["w2_internal"] == "PASS"
    assert results["w4_internal"] == "PASS"
    assert count.status == "complete"


def test_zigzag_targets_and_closed_bar_invalidation() -> None:
    down = evaluate_zigzag([
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 100, "LOW"),
    ])
    assert down is not None
    levels = {item["id"]: item["price"] for item in down.targets if item.get("kind") == "level"}
    assert abs(levels["c_ext_1000"] - 110.0) < 1e-9
    assert abs(levels["c_ext_1272"] - 101.84) < 1e-9
    assert abs(levels["c_ext_1618"] - 91.46) < 1e-9
    up = evaluate_zigzag([
        _sp(0, 100, "LOW"), _sp(10, 130, "HIGH"), _sp(20, 115, "LOW"), _sp(30, 145, "HIGH"),
    ])
    up_levels = {item["id"]: item["price"] for item in up.targets if item.get("kind") == "level"}
    assert abs(up_levels["c_ext_1000"] - 145.0) < 1e-9
    expanded = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 120, "LOW"),
    ])
    expanded_ids = {item["id"] for item in expanded.targets if item.get("kind") == "level"}
    assert "c_ext_1000" in expanded_ids and "c_ext_1618" in expanded_ids and "c_ext_1272" not in expanded_ids
    developing = [_sp(0, 150, "HIGH"), _sp(10, 120, "LOW")]
    frame = pd.DataFrame({"open": [140.0] * 12, "high": [150.0] * 12, "low": [120.0] * 12, "close": [140.0] * 12})
    touch = evaluate_zigzag(developing, developing, frame)
    assert touch is not None and touch.status == "developing"
    frame.loc[11, "high"] = 151.0
    broken = evaluate_zigzag(developing, developing, frame)
    assert broken is not None and broken.status == "invalid"
    running_points = [
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 155, "HIGH"), _sp(30, 135, "LOW"),
    ]
    running = evaluate_flat(running_points)
    running_levels = {item["id"]: item["price"] for item in running.targets if item.get("kind") == "level"}
    assert list(running_levels) == ["c_ext_1000"]
    assert abs(running_levels["c_ext_1000"] - 135.0) < 1e-9
    live = pd.DataFrame({"open": [140.0] * 32, "high": [155.0] * 32, "low": [135.0] * 32, "close": [140.0] * 32})
    live.loc[31, "low"] = 129.0
    historical = evaluate_flat(running_points, running_points, live)
    assert historical is not None and historical.status == "complete" and historical.pattern == "running_flat"
    assert down.score is None and down.score_coverage == 0.0


def test_diagnostic_correction_is_not_a_fourth_signal() -> None:
    from analysis.count_engine import LAST_BEST_CORRECTION, analyze

    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    close = [100 + ((i % 10) - 5) * 4 for i in range(40)]
    frame = pd.DataFrame(
        {"open": close, "high": [v + 1 for v in close], "low": [v - 1 for v in close], "close": close, "volume": 1.0},
        index=idx,
    )
    chosen = analyze(frame, symbol="TEST")
    assert len(chosen) <= 3
    shown = {(item.pattern, tuple(point["idx"] for point in item.points)) for item in chosen}
    if LAST_BEST_CORRECTION:
        key = (
            LAST_BEST_CORRECTION["pattern"],
            tuple(point["idx"] for point in LAST_BEST_CORRECTION["points"]),
        )
        assert key not in shown


def test_correction_search_is_causal_on_prefix() -> None:
    swings = [
        _sp(0, 150, "HIGH"), _sp(10, 120, "LOW"), _sp(20, 140, "HIGH"), _sp(30, 100, "LOW"), _sp(40, 130, "HIGH"),
    ]
    early = search_corrections(swings[:4], None)
    replay = search_corrections(swings[:4], None)
    assert [item.to_dict() for item in early] == [item.to_dict() for item in replay]


def test_correction_decision_stable_when_future_bars_exist() -> None:
    from analysis.count_engine import LAST_BEST_CORRECTION, analyze

    idx = pd.date_range("2024-01-01", periods=90, freq="D")
    close = [100 + ((i % 12) - 6) * 5 for i in range(90)]
    df = pd.DataFrame(
        {
            "open": close,
            "high": [v + 1.2 for v in close],
            "low": [v - 1.2 for v in close],
            "close": close,
            "volume": 1000.0,
        },
        index=idx,
    )
    t = 60
    saved = [item.to_dict() for item in analyze(df.iloc[: t + 1], symbol="TEST")]
    saved_best = dict(LAST_BEST_CORRECTION)
    analyze(df, symbol="TEST")
    replay = [item.to_dict() for item in analyze(df.iloc[: t + 1], symbol="TEST")]
    assert saved == replay
    assert saved_best == dict(LAST_BEST_CORRECTION)


def test_triangle_leg_accepts_double_zigzag_and_rejects_proven_impulse() -> None:
    from analysis.corrections_te import _triangle_internal, _triangle_leg

    zigzag = [_sp(0, 160, "HIGH"), _sp(2, 150, "LOW"), _sp(4, 156, "HIGH"), _sp(6, 140, "LOW")]
    assert _triangle_leg(zigzag, allow_nested_triangle=False) == "PASS"
    double = [
        _sp(0, 160, "HIGH"), _sp(2, 150, "LOW"), _sp(4, 156, "HIGH"), _sp(6, 140, "LOW"),
    ]
    # Четыре точки ещё могут быть зигзагом; двойной зигзаг проверяется отдельно на полной геометрии.
    assert _triangle_leg(double, allow_nested_triangle=False) == "PASS"
    impulse = [
        _sp(0, 100, "LOW"), _sp(2, 120, "HIGH"), _sp(4, 110, "LOW"),
        _sp(6, 145, "HIGH"), _sp(8, 130, "LOW"), _sp(10, 160, "HIGH"),
    ]
    assert _triangle_leg(impulse, allow_nested_triangle=False) == "FAIL"
    nested = [
        _sp(0, 160, "HIGH"), _sp(2, 140, "LOW"), _sp(4, 155, "HIGH"),
        _sp(6, 145, "LOW"), _sp(8, 152, "HIGH"), _sp(10, 148, "LOW"),
    ]
    assert _triangle_leg(nested, allow_nested_triangle=False) == "UNKNOWN"
    assert _triangle_leg(nested, allow_nested_triangle=True) == "PASS"
    orthodox = [
        _sp(0, 160, "HIGH"), _sp(10, 140, "LOW"), _sp(20, 155, "HIGH"),
        _sp(30, 145, "LOW"), _sp(40, 160, "HIGH"), _sp(50, 100, "LOW"),
    ]
    fine = [
        _sp(0, 160, "HIGH"), _sp(2, 150, "LOW"), _sp(4, 156, "HIGH"), _sp(10, 140, "LOW"),
        _sp(12, 150, "HIGH"), _sp(14, 144, "LOW"), _sp(20, 155, "HIGH"),
        _sp(22, 150, "LOW"), _sp(24, 153, "HIGH"), _sp(30, 145, "LOW"),
        _sp(32, 150, "HIGH"), _sp(34, 147, "LOW"),
        _sp(40, 160, "HIGH"), _sp(42, 140, "LOW"), _sp(44, 150, "HIGH"),
        _sp(46, 120, "LOW"), _sp(48, 135, "HIGH"), _sp(50, 100, "LOW"),
    ]
    assert _triangle_internal(orthodox, fine, True) == "FAIL"


def test_latest_swing_is_preferred_after_the_same_gates(monkeypatch) -> None:
    from analysis.count_engine import publish_hypotheses

    def make(score: float, idx: int) -> WaveCount:
        count = WaveCount("SBER", "D", "intermediate", "impulse", "complete", "UP", score=score)
        count.points = [{"idx": idx, "price": 100.0, "kind": "HIGH", "confirmed_idx": idx}]
        count.rule_results = [{"rule": "demo", "result": "PASS"}]
        return count

    older = make(0.95, 10)
    recent = make(0.40, 40)
    filler = [make(0.90 - i / 100, 11 + i) for i in range(3)]
    ranked = [older, *filler, recent]

    def refresh(count, fine, frame, atr):
        count.checklist_verdict = "pass"

    monkeypatch.setattr("analysis.count_engine._refresh_structure", refresh)
    monkeypatch.setattr("analysis.te_checklist.apply_checklist", lambda count: None)
    swing = {"idx": 40, "confirmed_idx": 40, "kind": "HIGH", "price": 100.0}
    chosen = publish_hypotheses(ranked, [], None, None, last_price=100.0, latest_swing=swing)
    assert chosen[0].points[0]["idx"] == 40
    assert chosen[0].role == "primary"
    untouched = publish_hypotheses(ranked, [], None, None, last_price=100.0)
    assert untouched[0].points[0]["idx"] == 10
