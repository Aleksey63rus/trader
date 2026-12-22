"""Оставшиеся правила уроков: видимый счёт, 105%, степени и подтверждение входа."""
import pandas as pd

from analysis.chart_overlay import degree_text_color, point_labels, wave_marker_symbol
from analysis.corrections_te import evaluate_flat, evaluate_triangle
from analysis.entry_confirm import confirmed_fractals, fractal_confirms
from analysis.harmony_te import opportunity_note, opportunity_window
from analysis.impulse_te import evaluate_impulse
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from analysis.te_checklist import PASS_COLOR
from analysis.visible_count import visible_wave_count
from config import PATTERN_PRIORITY


def _sp(idx, price, kind):
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def _labeled():
    return [
        _sp(0, 100.0, "LOW"),
        _sp(8, 120.0, "HIGH"),
        _sp(16, 110.0, "LOW"),
        _sp(40, 150.0, "HIGH"),
        _sp(48, 130.0, "LOW"),
        _sp(56, 160.0, "HIGH"),
    ]


def test_five_visible_waves_keep_impulse_complete():
    points = _labeled()
    count = evaluate_impulse(points, points, None, developing_tail=False)
    assert count is not None and count.status == "complete"
    assert visible_wave_count(points, points) == 5
    assert any("видимых волн 5" in item for item in count.position_evidence)


def test_seven_visible_waves_leave_impulse_unfinished():
    points = _labeled()
    swings = [
        _sp(0, 100.0, "LOW"),
        _sp(8, 120.0, "HIGH"),
        _sp(16, 110.0, "LOW"),
        _sp(24, 125.0, "HIGH"),
        _sp(32, 118.0, "LOW"),
        _sp(40, 150.0, "HIGH"),
        _sp(48, 130.0, "LOW"),
        _sp(56, 160.0, "HIGH"),
    ]
    count = evaluate_impulse(points, swings, None, developing_tail=False)
    assert count is not None
    assert visible_wave_count(points, swings) == 7
    assert count.status == "developing"
    assert count.structure_confirmed is False
    assert any("не 5, 9, 13 или 17" in item for item in count.position_evidence)


def test_nine_visible_waves_keep_impulse_complete():
    points = _labeled()
    swings = [
        _sp(0, 100.0, "LOW"),
        _sp(8, 120.0, "HIGH"),
        _sp(16, 110.0, "LOW"),
        _sp(22, 128.0, "HIGH"),
        _sp(28, 121.0, "LOW"),
        _sp(34, 140.0, "HIGH"),
        _sp(38, 133.0, "LOW"),
        _sp(40, 150.0, "HIGH"),
        _sp(48, 130.0, "LOW"),
        _sp(56, 160.0, "HIGH"),
    ]
    count = evaluate_impulse(points, swings, None, developing_tail=False)
    assert visible_wave_count(points, swings) == 9
    assert count is not None and count.status == "complete"


def test_stick_counts_as_one_visible_wave():
    stick = [_sp(0, 100.0, "LOW"), _sp(10, 140.0, "HIGH")]
    assert visible_wave_count(stick, stick) == 1


def test_expanded_flat_requires_lesson_105():
    expanded = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 156, "HIGH"), _sp(30, 120, "LOW"),
    ])
    gap = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 150.6, "HIGH"), _sp(30, 120, "LOW"),
    ])
    running = evaluate_flat([
        _sp(0, 150, "HIGH"), _sp(10, 130, "LOW"), _sp(20, 150.6, "HIGH"), _sp(30, 135, "LOW"),
    ])
    assert expanded is not None and expanded.pattern == "expanded_flat"
    assert gap is None
    assert running is not None and running.pattern == "running_flat"


def test_triangle_does_not_ban_complex_subwaves():
    count = evaluate_triangle([
        _sp(0, 160, "HIGH"),
        _sp(10, 140, "LOW"),
        _sp(20, 155, "HIGH"),
        _sp(30, 145, "LOW"),
        _sp(40, 152, "HIGH"),
        _sp(50, 148, "LOW"),
    ], atr=2, check_children=False)
    assert count is not None
    assert any("одной сложной подволны" in item for item in count.position_evidence)
    assert PATTERN_PRIORITY["regular_flat"] > PATTERN_PRIORITY["expanded_flat"]


def test_degree_marks_differ_and_do_not_use_pass_green():
    impulse = WaveCount(
        symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
        status="complete", direction="UP",
        points=[{"idx": 0, "price": 1, "kind": "LOW"}, {"idx": 1, "price": 2, "kind": "HIGH"}],
    )
    assert point_labels(impulse)[1] == "(1)"
    assert degree_text_color("primary") != degree_text_color("intermediate")
    assert degree_text_color("primary") != PASS_COLOR
    assert wave_marker_symbol("impulse") != wave_marker_symbol("zigzag")


def _fractal_frame(length, low_at=None):
    high = [10.0] * length
    low = [5.0] * length
    close = [7.0] * length
    if low_at is not None:
        low[low_at] = 1.0
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close})


def test_fractal_is_unknown_until_right_bars_exist():
    early = _fractal_frame(6, low_at=4)
    ready = _fractal_frame(7, low_at=4)
    assert all(index != 4 for _, index in confirmed_fractals(early))
    assert ("low", 4) in confirmed_fractals(ready)


def _proven(pattern="impulse"):
    count = WaveCount(
        symbol="TEST",
        timeframe="D",
        degree="intermediate",
        pattern=pattern,
        status="complete",
        direction="UP",
        structure_confirmed=True,
        points=[
            {"idx": 2, "price": 100, "kind": "LOW"},
            {"idx": 4, "price": 120, "kind": "HIGH"},
            {"idx": 8, "price": 110, "kind": "LOW"},
            {"idx": 12, "price": 140, "kind": "HIGH"},
            {"idx": 16, "price": 130, "kind": "LOW"},
            {"idx": 20, "price": 150, "kind": "HIGH"},
        ],
    )
    count.checklist_verdict = "pass"
    return count


def test_window_opens_for_analysis_after_fractal_and_still_offers_no_trade():
    primary = _proven()
    higher = _proven()
    frame = _fractal_frame(12, low_at=8)
    assert fractal_confirms(frame, primary) is True
    opened = opportunity_window(primary, higher, frame)
    assert opened["open"] is True
    note = opportunity_note(primary, higher, frame)
    assert note.startswith("Окно возможностей открыто для анализа")
    assert "не предлагает" in opened["reason"]


def test_flat_c_is_not_an_entry_impulse():
    primary = _proven("expanded_flat")
    higher = _proven()
    closed = opportunity_window(primary, higher, _fractal_frame(12))
    assert closed["open"] is False
    assert "C плоскости" in closed["reason"]
