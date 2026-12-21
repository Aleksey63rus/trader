"""Явные примеры границ принятого задания TE, с зеркальной проверкой."""
import pytest

from analysis.impulse_te import evaluate_impulse
from analysis.swing_detector import SwingPoint


def impulse(values, direction):
    start = "LOW" if direction == "UP" else "HIGH"
    other = "HIGH" if start == "LOW" else "LOW"
    points = [SwingPoint(i * 10, i * 10, price, start if i % 2 == 0 else other, i * 10)
              for i, price in enumerate(values)]
    return evaluate_impulse(points, points, None, developing_tail=False)


@pytest.mark.parametrize("direction, touch, crossed", [
    ("UP", [100, 120, 100, 150, 130, 160], [100, 120, 99, 150, 130, 160]),
    ("DOWN", [160, 140, 160, 110, 130, 100], [160, 140, 161, 110, 130, 100]),
])
def test_te_touch_and_crossing_have_distinct_results(direction, touch, crossed):
    # docs/AI_IMPLEMENTATION_BRIEF.md: касание разрешено, выход за уровень — нет.
    touching, breaking = impulse(touch, direction), impulse(crossed, direction)
    assert touching is not None and breaking is not None
    touch_rule = next(r["result"] for r in touching.rule_results if r["rule"] == "w2_holds_w1_start")
    break_rule = next(r["result"] for r in breaking.rule_results if r["rule"] == "w2_holds_w1_start")
    assert touch_rule == "PASS" and break_rule == "FAIL"
    assert breaking.status == "invalid"
