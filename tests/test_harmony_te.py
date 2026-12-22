"""Гармония ранжирует импульсы и не отменяет счёт. Окно возможностей не открывает сделку."""
from analysis.harmony_te import (
    harmony_note,
    impulse_harmony,
    opportunity_window,
    prefer_harmony,
)
from analysis.models import WaveCount
from analysis.corrections_te import evaluate_flat, evaluate_triangle
from analysis.swing_detector import SwingPoint


def _impulse(prices, idxs, verdict=""):
    kinds = ["LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH"]
    count = WaveCount(
        symbol="TEST",
        timeframe="D",
        degree="intermediate",
        pattern="impulse",
        status="complete",
        direction="UP",
        points=[
            {"idx": idx, "price": price, "kind": kind, "confirmed_idx": idx}
            for idx, price, kind in zip(idxs, prices, kinds)
        ],
    )
    count.checklist_verdict = verdict
    return count


def test_harmony_measures_similar_waves_higher_than_mismatched():
    close = impulse_harmony(_impulse([100, 120, 110, 140, 130, 150], [0, 10, 20, 30, 40, 50]))
    far = impulse_harmony(_impulse([100, 120, 110, 140, 138, 150], [0, 10, 20, 30, 32, 50]))
    assert close is not None and far is not None
    assert close["score"] > far["score"]
    assert "не запрет" in harmony_note(_impulse([100, 120, 110, 140, 130, 150], [0, 10, 20, 30, 40, 50]))


def test_prefer_harmony_keeps_proven_above_unproven():
    proven_weak = _impulse([100, 120, 110, 140, 138, 150], [0, 10, 20, 30, 32, 50], "pass")
    proven_close = _impulse([100, 120, 110, 140, 130, 150], [0, 10, 20, 30, 40, 50], "pass")
    open_close = _impulse([100, 130, 115, 150, 140, 160], [0, 8, 16, 24, 32, 40], "")
    ordered = prefer_harmony([proven_weak, open_close, proven_close])
    assert ordered[0] is proven_close
    assert ordered[1] is proven_weak
    assert ordered[2] is open_close


def test_window_stays_closed_without_proof_or_confirmation():
    count = _impulse([100, 120, 110, 140, 130, 150], [0, 10, 20, 30, 40, 50])
    count.checklist_verdict = "open"
    count.structure_confirmed = False
    closed = opportunity_window(count)
    assert closed["open"] is False
    count.checklist_verdict = "pass"
    count.structure_confirmed = True
    still = opportunity_window(count, None)
    assert still["open"] is False
    assert "старшего" in still["reason"]


def _swing(idx, price, kind):
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


def test_running_triangle_is_labeled_when_b_passes_start():
    points = [
        _swing(0, 160, "HIGH"),
        _swing(1, 140, "LOW"),
        _swing(2, 165, "HIGH"),
        _swing(3, 145, "LOW"),
        _swing(4, 152, "HIGH"),
        _swing(5, 148, "LOW"),
    ]
    count = evaluate_triangle(points, check_children=False)
    assert count is not None
    assert any("бегущий треугольник" in item for item in count.position_evidence)


def test_expanded_flat_records_measured_b_retrace():
    points = [
        _swing(0, 150, "HIGH"),
        _swing(1, 130, "LOW"),
        _swing(2, 156, "HIGH"),
        _swing(3, 120, "LOW"),
    ]
    count = evaluate_flat(points, check_children=False)
    assert count is not None
    assert any("105%" in item for item in count.position_evidence)
