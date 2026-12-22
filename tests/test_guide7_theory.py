"""Жёсткие правила уроков, закрытые после полного чтения плейлиста."""
import pandas as pd

from analysis.corrections_te import evaluate_flat, evaluate_zigzag
from analysis.diagonal_te import _leg_form
from analysis.swing_detector import SwingPoint


def _sp(idx, price, kind):
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def _impulse():
    return [
        _sp(0, 100.0, "LOW"),
        _sp(8, 120.0, "HIGH"),
        _sp(16, 110.0, "LOW"),
        _sp(40, 150.0, "HIGH"),
        _sp(48, 130.0, "LOW"),
        _sp(56, 160.0, "HIGH"),
    ]


def _triangle():
    return [
        _sp(0, 160.0, "HIGH"),
        _sp(10, 140.0, "LOW"),
        _sp(20, 155.0, "HIGH"),
        _sp(30, 145.0, "LOW"),
        _sp(40, 152.0, "HIGH"),
        _sp(50, 148.0, "LOW"),
    ]


def test_diagonal_corrective_leg_rejects_visible_impulse_and_triangle():
    assert _leg_form(_impulse(), allow_impulse=True) == "5"
    assert _leg_form(_impulse(), allow_impulse=False) == "FAIL"
    assert _leg_form(_triangle(), allow_impulse=False) == "FAIL"


def test_flat_b_rejects_visible_triangle():
    ends = [
        _sp(0, 150.0, "LOW"),
        _sp(10, 200.0, "HIGH"),
        _sp(60, 140.0, "LOW"),
        _sp(80, 220.0, "HIGH"),
    ]
    triangle = [
        _sp(10, 200.0, "HIGH"),
        _sp(20, 170.0, "LOW"),
        _sp(30, 190.0, "HIGH"),
        _sp(40, 160.0, "LOW"),
        _sp(50, 200.0, "HIGH"),
        _sp(60, 140.0, "LOW"),
    ]
    count = evaluate_flat(ends, ends, None, fine_swings=triangle, check_children=True)
    assert count is not None
    results = {item["rule"]: item["result"] for item in count.rule_results}
    assert results["b_internal"] == "FAIL"
    assert count.status == "invalid"


def test_zigzag_shadow_breaks_b_and_can_pass_c():
    points = [
        _sp(0, 150.0, "HIGH"),
        _sp(10, 120.0, "LOW"),
        _sp(20, 140.0, "HIGH"),
        _sp(30, 121.0, "LOW"),
    ]
    frame = pd.DataFrame({
        "open": [140.0] * 31,
        "high": [140.0] * 31,
        "low": [121.0] * 31,
        "close": [140.0] * 31,
    })
    frame.loc[15, "high"] = 151.0
    broken = evaluate_zigzag(points, points, frame)
    assert broken is not None and broken.status == "invalid"
    assert any(item["rule"] == "b_not_beyond_a_start" and item["result"] == "FAIL" for item in broken.rule_results)

    frame.loc[15, "high"] = 140.0
    frame.loc[25, "low"] = 119.0
    passed = evaluate_zigzag(points, points, frame)
    assert passed is not None and passed.status == "complete"
    assert any(item["rule"] == "c_passes_a_end" and item["result"] == "PASS" for item in passed.rule_results)
