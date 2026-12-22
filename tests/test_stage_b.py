"""Приёмка этапа B: правила импульса TE, частичные счета, цели и причинность."""
from __future__ import annotations

import pandas as pd

from analysis.count_engine import analyze
from analysis.impulse_te import evaluate_impulse, rank_counts, search_impulses, select_hypotheses
from analysis.models import WaveCount, guideline_score
from analysis.swing_detector import SwingPoint
from analysis.wave_analyzer import find_impulse
from signals.generator import evaluate_signal_eligibility


def _sp(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def _up() -> list[SwingPoint]:
    return [
        _sp(0, 100.0, "LOW"),
        _sp(10, 120.0, "HIGH"),
        _sp(20, 110.0, "LOW"),
        _sp(30, 150.0, "HIGH"),
        _sp(40, 130.0, "LOW"),
        _sp(50, 160.0, "HIGH"),
    ]


def _down() -> list[SwingPoint]:
    return [
        _sp(0, 160.0, "HIGH"),
        _sp(10, 140.0, "LOW"),
        _sp(20, 150.0, "HIGH"),
        _sp(30, 110.0, "LOW"),
        _sp(40, 130.0, "HIGH"),
        _sp(50, 100.0, "LOW"),
    ]


def _eval(points: list[SwingPoint]) -> WaveCount:
    count = evaluate_impulse(points, points, None, developing_tail=False)
    assert count is not None
    return count


def test_valid_up_and_down_impulses() -> None:
    up = _eval(_up())
    down = _eval(_down())
    assert up.status == "complete" and up.direction == "UP"
    assert down.status == "complete" and down.direction == "DOWN"
    assert up.structure_confirmed is False
    assert down.structure_confirmed is False


def test_wave2_touch_allowed_and_break_fails() -> None:
    touch = _up()
    touch[2] = _sp(20, 100.0, "LOW")
    assert _eval(touch).status == "complete"
    broken = _up()
    broken[2] = _sp(20, 99.0, "LOW")
    assert _eval(broken).status == "invalid"


def test_wave3_must_exceed_wave1_after_completion() -> None:
    pts = _up()
    pts[3] = _sp(30, 120.0, "HIGH")
    pts[4] = _sp(40, 112.0, "LOW")
    pts[5] = _sp(50, 125.0, "HIGH")
    assert _eval(pts).status == "invalid"


def test_wave3_length_rules() -> None:
    shorter_than_w1 = [
        _sp(0, 100.0, "LOW"),
        _sp(10, 130.0, "HIGH"),
        _sp(20, 120.0, "LOW"),
        _sp(30, 145.0, "HIGH"),
        _sp(40, 132.0, "LOW"),
        _sp(50, 147.0, "HIGH"),
    ]
    # W3 короче W1, но длиннее W5.
    assert _eval(shorter_than_w1).status == "complete"
    both = [
        _sp(0, 100.0, "LOW"),
        _sp(10, 130.0, "HIGH"),
        _sp(20, 120.0, "LOW"),
        _sp(30, 140.0, "HIGH"),
        _sp(40, 128.0, "LOW"),
        _sp(50, 160.0, "HIGH"),
    ]
    assert _eval(both).status == "invalid"


def test_wave4_full_retrace_and_overlap_fail() -> None:
    full = _up()
    full[4] = _sp(40, 110.0, "LOW")
    assert _eval(full).status == "invalid"
    overlap = _up()
    overlap[4] = _sp(40, 120.0, "LOW")
    checked = _eval(overlap)
    assert checked.overlap_exception or checked.status == "invalid"
    assert checked.structure_confirmed is False


def test_truncated_wave5_is_flag_not_rejection() -> None:
    pts = _up()
    pts[5] = _sp(50, 145.0, "HIGH")
    count = _eval(pts)
    assert count.status == "complete"
    assert count.truncated is True
    assert count.truncation_confirmed is False
    assert any("усечение предварительно" in item for item in count.position_evidence)


def test_incomplete_wave5_is_not_truncation() -> None:
    count = evaluate_impulse(_up()[:5], _up()[:5], None, developing_tail=True)
    assert count is not None
    assert count.status == "developing"
    assert count.truncated is False
    assert count.current_wave == "5"


def test_partial_prefixes_are_developing() -> None:
    for n, wave in ((2, "2"), (3, "3"), (4, "4"), (5, "5")):
        count = evaluate_impulse(_up()[:n], _up()[:n], None)
        assert count is not None
        assert count.status == "developing"
        assert count.current_wave == wave
        assert count.structure_confirmed is False


def test_extended_wave3_keeps_internal_pivots() -> None:
    seven = [
        _sp(0, 100.0, "LOW"),
        _sp(8, 118.0, "HIGH"),
        _sp(16, 108.0, "LOW"),
        _sp(24, 130.0, "HIGH"),
        _sp(28, 122.0, "LOW"),
        _sp(32, 148.0, "HIGH"),
        _sp(40, 128.0, "LOW"),
        _sp(48, 158.0, "HIGH"),
    ]
    seven_found = search_impulses(seven, None)
    full = [c for c in seven_found if len(c.points) == 6 and c.points[0]["idx"] == 0 and c.points[-1]["idx"] == 48]
    assert full and all(item.status == "developing" for item in full)
    swings = sorted(
        seven + [_sp(36, 140.0, "LOW"), _sp(38, 152.0, "HIGH")],
        key=lambda point: point.idx,
    )
    found = search_impulses(swings, None)
    complete = [c for c in found if c.status == "complete" and len(c.points) == 6]
    assert complete
    kept = False
    for chosen in complete:
        wave3_start, wave3_end = chosen.points[2]["idx"], chosen.points[3]["idx"]
        internals = [p.idx for p in swings if wave3_start < p.idx < wave3_end]
        if internals and chosen.points[3]["idx"] == 32:
            kept = True
    assert kept


def test_score_none_and_coverage_none() -> None:
    score, coverage = guideline_score([(0.3, None), (0.2, None)])
    assert score is None
    empty_score, empty_coverage = guideline_score([(0.3, "NOT_APPLICABLE")])
    assert empty_score is None and empty_coverage is None


def test_targets_and_cluster_are_present() -> None:
    count = _eval(_up())
    levels = [t for t in count.targets if t.get("kind") == "level"]
    assert {t["id"] for t in levels} >= {"w2_ret_618", "w3_ext_1618", "w4_ret_382", "w5_ext_100"}
    assert count.invalidation_price is not None


def test_primary_change_does_not_invalidate_previous() -> None:
    first = _eval(_up())
    second = _eval(_down())
    first.score = 0.2
    second.score = 0.9
    ranked = select_hypotheses(rank_counts([first, second], last_price=150.0))
    assert ranked[0].direction == "DOWN"
    assert ranked[1].direction == "UP"
    assert ranked[1].status == "complete"
    assert ranked[1].role == "alternate"


def test_unconfirmed_structure_emits_no_signal() -> None:
    waves = find_impulse(_up())
    assert waves
    assert evaluate_signal_eligibility(waves[0])[0] is False


def test_interval_extreme_can_break_valid_orthodox_point() -> None:
    points = _up()
    high = [p.price for p in points]
    low = [p.price for p in points]
    # Ортодоксальная точка волны 2 допустима, но внутри интервала low уходит ниже начала волны 1.
    frame = pd.DataFrame(
        {
            "open": [100.0] * 51,
            "high": [160.0] * 51,
            "low": [100.0] * 51,
            "close": [120.0] * 51,
            "volume": [1.0] * 51,
        }
    )
    for point in points:
        frame.loc[point.idx, "high"] = point.price if point.kind == "HIGH" else point.price + 1
        frame.loc[point.idx, "low"] = point.price if point.kind == "LOW" else point.price - 1
    frame.loc[15, "low"] = 99.0
    count = evaluate_impulse(points, points, frame, developing_tail=False)
    assert count is not None
    assert count.status == "invalid"


def _level(count: WaveCount, name: str) -> float:
    for item in count.targets:
        if item.get("id") == name:
            return float(item["price"])
    raise AssertionError(name)


def test_numeric_targets_follow_brief_formulas() -> None:
    up = evaluate_impulse(_up()[:5], _up()[:5], None, developing_tail=False)
    assert up is not None
    assert abs(_level(up, "w2_ret_500") - 110.0) < 1e-9
    assert abs(_level(up, "w2_ret_618") - 107.64) < 1e-9
    assert abs(_level(up, "w3_ext_1618") - 142.36) < 1e-9
    assert abs(_level(up, "w3_ext_200") - 150.0) < 1e-9
    assert abs(_level(up, "w3_ext_2618") - 162.36) < 1e-9
    assert abs(_level(up, "w4_ret_382") - 134.72) < 1e-9
    assert abs(_level(up, "w4_ret_500") - 130.0) < 1e-9
    assert abs(_level(up, "w5_ext_100") - 150.0) < 1e-9
    assert abs(_level(up, "w5_ext_618") - 142.36) < 1e-9

    down_pts = _down()[:5]
    down = evaluate_impulse(down_pts, down_pts, None, developing_tail=False)
    assert down is not None
    assert abs(_level(down, "w2_ret_500") - 150.0) < 1e-9
    assert abs(_level(down, "w3_ext_1618") - 117.64) < 1e-9
    assert abs(_level(down, "w5_ext_100") - 110.0) < 1e-9

    early = evaluate_impulse(_up()[:2], _up()[:2], None, developing_tail=False)
    assert early is not None
    ids = {item.get("id") for item in early.targets}
    assert "w2_ret_618" in ids
    assert "w3_ext_1618" not in ids
    assert "w5_ext_100" not in ids


def _path_frame(points: list[SwingPoint]) -> pd.DataFrame:
    n = points[-1].idx + 1
    close = [points[0].price] * n
    for left, right in zip(points, points[1:]):
        span = right.idx - left.idx
        for step in range(span + 1):
            close[left.idx + step] = left.price + (right.price - left.price) * step / span
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1.0] * n,
        }
    )


def test_corrective_wave_need_not_end_on_absolute_extreme() -> None:
    points = _up()
    frame = _path_frame(points)
    # Как в бегущей плоскости: внутренний минимум волны 4 ниже ортодоксального конца, но правила TE не сломаны.
    frame.loc[35, "low"] = 125.0
    count = evaluate_impulse(points, points, frame, developing_tail=False)
    assert count is not None
    assert count.status == "complete"
    assert not any(rule["rule"].endswith("orthodox_extreme") for rule in count.rule_results)


def test_motive_wave_extreme_still_required() -> None:
    points = _up()
    frame = _path_frame(points)
    frame.loc[25, "high"] = 151.0
    count = evaluate_impulse(points, points, frame, developing_tail=False)
    assert count is not None
    assert count.status == "invalid"


def _decision_snapshot(counts: list[WaveCount]) -> list[dict]:
    frozen = []
    for count in counts:
        frozen.append(
            {
                "role": count.role,
                "direction": count.direction,
                "points": count.points,
                "rules": count.rule_results,
                "score": count.score,
                "coverage": count.score_coverage,
                "current_wave": count.current_wave,
                "current_wave_status": count.current_wave_status,
                "targets": count.targets,
                "invalidation_price": count.invalidation_price,
                "invalidation_rule": count.invalidation_rule,
            }
        )
    return frozen


def test_historical_decision_stable_when_future_bars_exist() -> None:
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
    saved = _decision_snapshot(analyze(df.iloc[: t + 1], symbol="TEST"))
    analyze(df, symbol="TEST")
    replay = _decision_snapshot(analyze(df.iloc[: t + 1], symbol="TEST"))
    assert saved == replay


def test_closed_bar_invalidates_without_new_swing() -> None:
    points = _up()[:2]
    frame = _path_frame(points + [_sp(15, 112.0, "LOW")])
    frame.loc[15, "low"] = 100.0
    touch = evaluate_impulse(points, points, frame, developing_tail=True)
    assert touch is not None and touch.status != "invalid"
    frame.loc[15, "low"] = 99.0
    broken = evaluate_impulse(points, points, frame, developing_tail=True)
    assert broken is not None and broken.status == "invalid"


def _tail_frame(points: list[SwingPoint], last_idx: int, high: float, low: float) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "open": [low] * (last_idx + 1),
            "high": [high] * (last_idx + 1),
            "low": [low] * (last_idx + 1),
            "close": [(high + low) / 2] * (last_idx + 1),
            "volume": [1.0] * (last_idx + 1),
        }
    )
    for point in points:
        frame.loc[point.idx, "high"] = max(high, point.price)
        frame.loc[point.idx, "low"] = min(low, point.price)
        frame.loc[point.idx, "close"] = point.price
    return frame


def test_developing_wave3_breaks_on_later_closed_bar_and_stays_broken() -> None:
    down = _down()[:3]
    frame = _tail_frame(down, 28, high=149.0, low=141.0)
    live = evaluate_impulse(down, down, frame, developing_tail=True)
    assert live is not None and live.status == "developing" and live.invalidation_price == 150.0
    frame.loc[24, "high"] = 150.0
    touch = evaluate_impulse(down, down, frame, developing_tail=True)
    assert touch is not None and touch.status == "developing"
    frame.loc[24, "high"] = 151.0
    broken = evaluate_impulse(down, down, frame, developing_tail=True)
    assert broken is not None and broken.status == "invalid"
    frame.loc[28, "high"] = 148.0
    frame.loc[28, "close"] = 145.0
    stayed = evaluate_impulse(down, down, frame, developing_tail=True)
    assert stayed is not None and stayed.status == "invalid"
    found = search_impulses(down, frame)
    assert all(tuple(point["idx"] for point in item.points) != (0, 10, 20) for item in found)

    up = _up()[:3]
    up_frame = _tail_frame(up, 28, high=119.0, low=111.0)
    up_live = evaluate_impulse(up, up, up_frame, developing_tail=True)
    assert up_live is not None and up_live.status == "developing" and up_live.invalidation_price == 110.0
    up_frame.loc[24, "low"] = 109.0
    up_broken = evaluate_impulse(up, up, up_frame, developing_tail=True)
    assert up_broken is not None and up_broken.status == "invalid"


def test_completed_impulse_is_not_rewritten_by_later_bars() -> None:
    points = _down()
    frame = _path_frame(points)
    extra = pd.DataFrame(
        {
            "open": [110.0] * 10,
            "high": [112.0] * 10,
            "low": [108.0] * 10,
            "close": [110.0] * 10,
            "volume": [1.0] * 10,
        }
    )
    frame = pd.concat([frame, extra], ignore_index=True)
    frame.loc[55, "high"] = 140.0
    count = evaluate_impulse(points, points, frame, developing_tail=True)
    assert count is not None and count.status == "complete"


def test_exact_duplicate_hypotheses_are_removed() -> None:
    first = _eval(_up())
    second = _eval(_up())
    chosen = select_hypotheses(rank_counts([first, second], last_price=150.0))
    assert len(chosen) == 1


def test_adapter_keeps_none_score() -> None:
    waves = find_impulse(_up())
    assert waves
    assert waves[0].score is None or 0.0 <= waves[0].score <= 1.0
    if waves[0].score is None:
        assert waves[0].confidence_score == 0.0


def test_search_report_records_limits() -> None:
    report: dict = {}
    search_impulses(_up(), None, report=report)
    assert report["candidates_checked"] >= 1
    assert report["outcome"] in {"found", "no_valid_model", "not_found_within_search_limits"}
    assert report["max_skip_pivots"] == 5


def test_analyzer_causality_on_prefix() -> None:
    idx = pd.date_range("2024-01-01", periods=80, freq="D")
    close = [100 + ((i % 12) - 6) * 5 for i in range(80)]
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
    for t in (40, 55, 70):
        first = analyze(df.iloc[: t + 1], symbol="TEST")
        second = analyze(df.iloc[: t + 1], symbol="TEST")
        assert [c.to_dict() for c in first] == [c.to_dict() for c in second]
        for count in first:
            for point in count.points:
                assert point["confirmed_idx"] is None or point["confirmed_idx"] <= t
