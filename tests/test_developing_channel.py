"""Не проверяем завершённую пятую волну до появления её конечной точки."""
from analysis.impulse_te import _guidelines
from analysis.swing_detector import SwingPoint


def point(index, price, kind):
    return SwingPoint(idx=index, timestamp=index, price=price, kind=kind, confirmed_idx=index)


def test_unfinished_fifth_wave_has_unknown_channel_and_no_fake_score():
    points = [point(0, 100, "LOW"), point(10, 120, "HIGH"), point(20, 110, "LOW"),
              point(30, 135, "HIGH"), point(40, 125, "LOW")]
    guidelines, score, coverage = _guidelines(points, "UP", [], None, None)
    assert next(item["result"] for item in guidelines if item["name"] == "channel") == "UNKNOWN"
    assert score is None
    assert coverage == 0.0


def test_channel_is_checked_when_the_fifth_endpoint_is_available():
    first = [point(0, 100, "LOW"), point(10, 120, "HIGH"), point(20, 110, "LOW"),
             point(30, 135, "HIGH"), point(40, 125, "LOW")]
    for price, expected in [(132.5, "PASS"), (155.0, "FAIL")]:
        guidelines, score, coverage = _guidelines(first + [point(50, price, "HIGH")], "UP", [], None, None)
        assert next(item["result"] for item in guidelines if item["name"] == "channel") == expected
        assert score == (1.0 if expected == "PASS" else 0.0)
        assert coverage > 0
