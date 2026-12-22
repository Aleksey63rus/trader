"""Чек-лист страницы elliott-tabs: отказ варианта, зелёная и красная разметка."""
from analysis.chart_figure import build_figure
from analysis.impulse_te import evaluate_impulse
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from analysis.te_checklist import FAIL_COLOR, PAGE_CHECKLIST, PASS_COLOR, apply_checklist, evaluate_checklist
import pandas as pd


def _sp(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(idx, f"2024-01-{idx + 1:02d}", price, kind, idx)


def _count(pattern: str, prices: list[float], direction: str, status: str = "complete") -> WaveCount:
    points = []
    start = "LOW" if direction == "UP" else "HIGH"
    other = "HIGH" if start == "LOW" else "LOW"
    for index, price in enumerate(prices):
        kind = start if index % 2 == 0 else other
        points.append({"idx": index, "price": price, "kind": kind, "timestamp": f"2024-01-{index + 1:02d}"})
    return WaveCount("TEST", "D", "intermediate", pattern, status, direction, points=points, role="primary")


def test_page_inventory_keeps_live_wording() -> None:
    assert PAGE_CHECKLIST["impulse"]["UP"][1] == "3 пробивает максимум 1"
    assert PAGE_CHECKLIST["zigzag"]["DOWN"][3] == "Волна C пробивает минимум A"
    assert PAGE_CHECKLIST["zigzag"]["UP"][3] == "Волна C пробивает максимум"
    assert PAGE_CHECKLIST["triangle"]["UP"][1] == "Окончание волны C ниже окончания волны A"
    assert PAGE_CHECKLIST["flat"]["DOWN"][0] == "Волна B пробивает максимум волны A"
    assert len(PAGE_CHECKLIST) == 7


def test_up_impulse_passes_visible_rules() -> None:
    points = [
        _sp(0, 100, "LOW"), _sp(1, 120, "HIGH"), _sp(2, 108, "LOW"),
        _sp(3, 150, "HIGH"), _sp(4, 130, "LOW"), _sp(5, 165, "HIGH"),
    ]
    checked = evaluate_impulse(points, points, None, developing_tail=False)
    assert checked is not None and checked.status == "complete"
    result = evaluate_checklist(checked)
    assert result["verdict"] == "open"
    assert all(item["result"] != "FAIL" for item in result["items"])
    assert any(item["result"] == "UNKNOWN" for item in result["items"])


def test_wave4_touching_wave1_fails_impulse_checklist() -> None:
    count = _count("impulse", [100, 120, 108, 150, 120, 165], "UP")
    result = evaluate_checklist(count)
    failed = [item["label"] for item in result["items"] if item["result"] == "FAIL"]
    assert result["verdict"] == "fail"
    assert "4 не заходит в зону 1 (не касается максимума 1)" in failed


def test_down_zigzag_requires_c_to_break_a_low() -> None:
    held = _count("zigzag", [150, 120, 140, 125], "DOWN")
    broken = _count("zigzag", [150, 120, 140, 110], "DOWN")
    assert evaluate_checklist(held)["verdict"] == "fail"
    assert evaluate_checklist(broken)["verdict"] == "open"


def test_guide_triangle_types_pass_and_broken_bounds_fail() -> None:
    contracting = _count("triangle", [160, 140, 155, 145, 152, 148], "DOWN")
    expanding = _count("triangle", [160, 140, 155, 130, 165, 120], "DOWN")
    broken = _count("triangle", [160, 140, 155, 130, 150, 148], "DOWN")
    assert evaluate_checklist(contracting)["verdict"] == "open"
    assert evaluate_checklist(expanding)["verdict"] == "open"
    assert evaluate_checklist(broken)["verdict"] == "fail"


def test_regular_flat_uses_guide_rules_not_expanded_flat_tab() -> None:
    regular = _count("regular_flat", [150, 130, 149, 131], "DOWN")
    shallow = _count("regular_flat", [150, 130, 140, 131], "DOWN")
    assert evaluate_checklist(regular)["verdict"] == "open"
    assert evaluate_checklist(shallow)["verdict"] == "fail"


def test_failed_checklist_marks_count_invalid() -> None:
    count = _count("impulse", [100, 120, 108, 150, 120, 165], "UP")
    apply_checklist(count)
    assert count.status == "invalid"
    assert count.checklist_verdict == "fail"


def test_prior_chain_skips_impulse_that_fails_checklist() -> None:
    from analysis.wave_chain import prior_chain

    def wave(pattern, prices, indexes, direction="UP"):
        start = "LOW" if direction == "UP" else "HIGH"
        other = "HIGH" if start == "LOW" else "LOW"
        return WaveCount(
            "TEST", "D", "intermediate", pattern, "complete", direction,
            points=[
                {"idx": idx, "price": price, "kind": start if offset % 2 == 0 else other, "timestamp": f"2026-01-{idx+1:02d}"}
                for offset, (price, idx) in enumerate(zip(prices, indexes))
            ],
            current_wave="5" if pattern == "impulse" else "C",
            current_wave_status="complete",
            score=0.5,
        )

    current = wave("impulse", [100, 110, 104], [12, 13, 14])
    current.status = "developing"
    current.current_wave_status = "developing"
    bad = wave("impulse", [80, 120, 90, 150, 110, 100], [6, 7, 8, 9, 10, 12])
    good = wave("zigzag", [140, 110, 130, 100], [8, 9, 10, 12], direction="DOWN")
    chain = prior_chain(current, [bad, good])
    assert [item.pattern for item in chain] == ["zigzag"]


def test_chart_colors_pass_green_and_fail_red() -> None:
    index = pd.date_range("2024-01-01", periods=8, freq="D")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 170.0, "low": 90.0, "close": 120.0, "volume": 10.0},
        index=index,
    )
    passed = _count("impulse", [100, 120, 108, 150, 130, 165], "UP")
    passed.rule_results = [
        {"rule": "w1_internal", "result": "PASS"},
        {"rule": "w3_internal", "result": "PASS"},
        {"rule": "w5_internal", "result": "PASS"},
    ]
    failed = _count("impulse", [100, 120, 108, 150, 120, 165], "UP")
    failed.role = "rejected"
    failed.status = "invalid"
    for count in (passed, failed):
        for point, stamp in zip(count.points, index):
            point["timestamp"] = str(stamp.date())
            point["idx"] = int(frame.index.get_loc(stamp))
    green = build_figure("SBER", frame, frame, [passed], [], source="test")
    red = build_figure("SBER", frame, frame, [failed], [], source="test")
    green_line = next(trace for trace in green.data if str(trace.name).startswith("Основной"))
    red_line = next(trace for trace in red.data if str(trace.name).startswith("Непрошедший"))
    assert green_line.line.color == PASS_COLOR
    assert red_line.line.color == FAIL_COLOR
    unproven = _count("impulse", [100, 120, 108, 150, 130, 165], "UP")
    for point, stamp in zip(unproven.points, index):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(frame.index.get_loc(stamp))
    open_figure = build_figure("SBER", frame, frame, [unproven], [], source="test")
    open_line = next(trace for trace in open_figure.data if str(trace.name).startswith("Основной"))
    assert open_line.line.color != PASS_COLOR
    assert evaluate_checklist(unproven)["verdict"] == "open"
