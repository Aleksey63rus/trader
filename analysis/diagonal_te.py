"""Диагонали TE. Отдельная модель: перекрытие волны 4 с волной 1 обязательно."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis.impulse_te import (
    _cmp_beyond,
    _direction,
    _enters_zone,
    _expected_kinds,
    _last_price,
    _point_dict,
    _tail_breaks_invalidation,
    _targets,
    _wave_ranges,
    dedupe_counts,
    rank_counts,
)
from analysis.models import WaveCount, guideline_score
from analysis.search_trace import record_primary
from analysis.rules_te import pct_length, wave3_not_shortest
from analysis.swing_detector import SwingPoint
from config import MAX_SEARCH_SWINGS, MAX_SKIP_PIVOTS, RULES_VERSION

_LEADING_ROLES = {"1", "w1", "A"}
_ENDING_ROLES = {"5", "w5", "C"}


def _rule(name: str, result: str) -> dict[str, str]:
    return {"rule": name, "result": result}


def _shape(points: list[SwingPoint]) -> str:
    if len(points) < 6:
        return "unknown"
    lengths = [pct_length(points[i].price, points[i + 1].price) for i in range(5)]
    if any(item is None for item in lengths):
        return "unknown"
    l1, l2, l3, l4, l5 = lengths
    if l3 < l1 and l4 < l2 and l5 < l3:
        return "contracting"
    if l3 > l1 and l4 > l2 and l5 > l3:
        return "expanding"
    return "neither"


def parent_role_result(pattern: str, parent_role: str | None) -> str:
    if parent_role is None:
        return "UNKNOWN"
    role = str(parent_role)
    if pattern == "leading_diagonal":
        return "PASS" if role in _LEADING_ROLES else "FAIL"
    if pattern == "ending_diagonal":
        return "PASS" if role in _ENDING_ROLES else "FAIL"
    return "UNKNOWN"


def evaluate_diagonal(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    kind: str,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    developing_tail: bool = True,
    depth: int = 0,
    parent_role: str | None = None,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
) -> WaveCount | None:
    if kind not in {"leading", "ending"} or not points:
        return None
    direction = _direction(points)
    if direction is None or [point.kind for point in points] != _expected_kinds(direction, len(points)):
        return None
    swings = swings or points
    last_idx = len(df) - 1 if df is not None else max(point.idx for point in swings)
    complete = len(points) == 6
    ranges = _wave_ranges(points, swings, df, last_idx if developing_tail else points[-1].idx)
    rules: list[dict[str, str]] = []
    failed = False

    def add(name: str, result: str) -> None:
        nonlocal failed
        rules.append(_rule(name, result))
        if result == "FAIL":
            failed = True

    tail = ranges[-1] if ranges and int(ranges[-1]["wave"]) == len(points) else None
    # Конец волны — экстремум своего участка. Иначе подпись пропускает настоящий разворот.
    for wave_no in range(1, len(points)):
        if wave_no > len(ranges):
            break
        wave = ranges[wave_no - 1]
        end = points[wave_no]
        if end.kind == "HIGH" and wave["high"] > end.price + 1e-9:
            add(f"w{wave_no}_end_extreme", "FAIL")
        elif end.kind == "LOW" and wave["low"] < end.price - 1e-9:
            add(f"w{wave_no}_end_extreme", "FAIL")
        else:
            add(f"w{wave_no}_end_extreme", "PASS")
    if len(points) >= 3:
        extreme = ranges[1]["low"] if direction == "UP" else ranges[1]["high"]
        orthodox_ok = _cmp_beyond(direction, points[2].price, points[0].price, strict=False)
        interval_ok = _cmp_beyond(direction, extreme, points[0].price, strict=False)
        add("w2_holds_w1_start", "PASS" if orthodox_ok and interval_ok else "FAIL")
    elif len(points) == 2 and developing_tail and tail is not None:
        extreme = tail["low"] if direction == "UP" else tail["high"]
        add("w2_holds_w1_start", "PASS" if _cmp_beyond(direction, extreme, points[0].price, strict=False) else "FAIL")
    else:
        add("w2_holds_w1_start", "UNKNOWN")

    if len(points) >= 4:
        extreme = ranges[2]["high"] if direction == "UP" else ranges[2]["low"]
        orthodox_ok = _cmp_beyond(direction, points[3].price, points[1].price, strict=True)
        interval_ok = _cmp_beyond(direction, extreme, points[1].price, strict=True)
        add("w3_exceeds_w1", "PASS" if orthodox_ok and interval_ok else "FAIL")
    elif len(points) == 3 and developing_tail and tail is not None:
        extreme = tail["high"] if direction == "UP" else tail["low"]
        add("w3_exceeds_w1", "PASS" if _cmp_beyond(direction, extreme, points[1].price, strict=True) else "UNKNOWN")
    else:
        add("w3_exceeds_w1", "UNKNOWN")

    if len(points) >= 5:
        extreme = ranges[3]["low"] if direction == "UP" else ranges[3]["high"]
        holds = _cmp_beyond(direction, points[4].price, points[2].price, strict=True) and _cmp_beyond(direction, extreme, points[2].price, strict=True)
        add("w4_holds_before_w2_end", "PASS" if holds else "FAIL")
        overlap = _enters_zone(direction, points[4].price, points[1].price) and _enters_zone(direction, extreme, points[1].price)
        add("w4_overlaps_w1", "PASS" if overlap else "FAIL")
    elif len(points) == 4 and developing_tail and tail is not None:
        extreme = tail["low"] if direction == "UP" else tail["high"]
        add("w4_holds_before_w2_end", "FAIL" if not _cmp_beyond(direction, extreme, points[2].price, strict=True) else "UNKNOWN")
        add("w4_overlaps_w1", "PASS" if _enters_zone(direction, extreme, points[1].price) else "UNKNOWN")
    else:
        add("w4_holds_before_w2_end", "UNKNOWN")
        add("w4_overlaps_w1", "UNKNOWN")

    l1 = pct_length(points[0].price, points[1].price) if len(points) >= 2 else None
    l3 = pct_length(points[2].price, points[3].price) if len(points) >= 4 else None
    l5 = pct_length(points[4].price, points[5].price) if len(points) >= 6 else None
    add("w3_not_shortest", wave3_not_shortest(l1, l3, l5) if len(points) >= 4 else "UNKNOWN")

    shape = _shape(points)
    truncated = False
    if complete:
        passed = points[5].price > points[3].price if direction == "UP" else points[5].price < points[3].price
        truncated = not passed
        add("shape", "PASS" if shape in {"contracting", "expanding"} else "FAIL")
        if kind == "leading":
            add("w5_passes_w3", "PASS" if passed else "FAIL")
            add("no_truncation", "PASS" if not truncated else "FAIL")
        elif shape == "expanding":
            add("w5_passes_w3", "PASS" if passed else "FAIL")
            add("no_truncation", "PASS" if not truncated else "FAIL")
        else:
            add("w5_may_truncate", "PASS")
    else:
        add("shape", "UNKNOWN")

    pattern = "leading_diagonal" if kind == "leading" else "ending_diagonal"
    add("parent_role", parent_role_result(pattern, parent_role))
    for item in _internals(points, fine_swings, kind, depth):
        add(item["rule"], item["result"])

    if failed:
        status = "invalid"
    elif complete:
        status = "complete"
    else:
        status = "developing"
    own_rules = [item for item in rules if not (item["rule"] == "parent_role" and parent_role is None)]
    structure_confirmed = status == "complete" and all(item["result"] == "PASS" for item in own_rules)
    current = "5" if complete else str(min(len(points), 5))
    current_status = "complete" if complete else "developing"
    invalidation_price, invalidation_rule, invalidation_reason = _invalidation(points, current, complete)
    targets = _targets(points, direction, atr) if len(points) >= 2 else []
    score, coverage = guideline_score([
        (0.30, None), (0.20, "NOT_APPLICABLE"), (0.15, None), (0.15, None), (0.10, None), (0.10, "NOT_APPLICABLE"),
    ])
    evidence = [
        f"{kind} {shape} diagonal",
        "диагональ не является импульсом с отключённым перекрытием",
        "чередование к диагонали не применяется",
    ]
    count = WaveCount(
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        pattern=pattern,
        status=status,
        direction=direction,
        structure_confirmed=structure_confirmed,
        truncated=bool(truncated and kind == "ending" and shape == "contracting"),
        truncation_confirmed=False,
        points=[_point_dict(point) for point in points],
        wave_ranges=ranges,
        rule_results=rules,
        score=score,
        score_coverage=coverage,
        invalidation_price=invalidation_price,
        invalidation_rule=invalidation_rule,
        invalidation_reason=invalidation_reason,
        targets=targets,
        rules_version=RULES_VERSION,
        current_wave=current,
        current_wave_status=current_status,
        position_evidence=evidence,
        source_rules="TE",
    )
    if developing_tail and not complete and df is not None and invalidation_price is not None and status != "invalid":
        if _tail_breaks_invalidation(df, points[-1].idx, direction, current, invalidation_price):
            count.status = "invalid"
            count.structure_confirmed = False
            count.invalidation_reason = (count.invalidation_reason or "") + "; закрытая свеча нарушила цену отмены"
    return count


def _invalidation(points: list[SwingPoint], current: str, complete: bool) -> tuple[float | None, str | None, str | None]:
    if current == "2" and points:
        return points[0].price, "w2_beyond_w1_start", "волна 2 зашла за начало волны 1"
    if current == "3" and len(points) >= 3:
        return points[2].price, "w3_breaks_w2_end", "цена вернулась за конец волны 2"
    if current == "4" and len(points) >= 3:
        return points[2].price, "w4_beyond_w2_end", "волна 4 зашла за конец волны 2"
    if current == "5" and len(points) >= 5 and not complete:
        return points[4].price, "w5_breaks_w4_end", "волна 5 вернулась за конец волны 4"
    return None, None, None


_LEADING_SEQUENCES = {("5", "5", "5"), ("5", "3", "3"), ("3", "3", "5"), ("3", "3", "3")}


def _leg_form(inside: list[SwingPoint], allow_impulse: bool) -> str:
    """5 — импульс, 3 — зигзаг, UNKNOWN — данных мало, FAIL — состав виден и недопустим."""
    from analysis.corrections_te import _zigzag_leg
    from analysis.impulse_te import evaluate_impulse

    zigzag = _zigzag_leg(inside)
    impulse = "UNKNOWN"
    if len(inside) == 6:
        checked = evaluate_impulse(inside, inside, None, fine_swings=None, developing_tail=False, depth=1)
        if checked is not None and checked.status == "complete" and not any(
            item["result"] == "FAIL" for item in checked.rule_results if not item["rule"].endswith("_internal")
        ):
            impulse = "PASS"
        elif checked is not None and any(item["result"] == "FAIL" for item in checked.rule_results if not item["rule"].endswith("_internal")):
            impulse = "FAIL"
    # Корректирующее звено диагонали и любая волна конечной диагонали — зигзаг, не импульс и не треугольник.
    if not allow_impulse and impulse == "PASS":
        return "FAIL"
    if len(inside) == 6:
        from analysis.corrections_te import evaluate_triangle

        triangle = evaluate_triangle(inside, atr=1.0, check_children=False)
        if triangle is not None and triangle.status == "complete" and zigzag != "PASS" and impulse != "PASS":
            return "FAIL"
    if allow_impulse and impulse == "PASS":
        return "5"
    if zigzag == "PASS":
        return "3"
    if len(inside) < 4 or (allow_impulse and len(inside) < 6 and zigzag == "UNKNOWN"):
        return "UNKNOWN"
    if zigzag == "FAIL" and (not allow_impulse or impulse == "FAIL"):
        return "FAIL"
    return "UNKNOWN"


def _internals(points: list[SwingPoint], fine_swings: list[SwingPoint] | None, kind: str, depth: int) -> list[dict[str, str]]:
    names = ("w1_internal", "w2_internal", "w3_internal", "w4_internal", "w5_internal")
    if depth > 0 or fine_swings is None or len(points) < 2:
        return [_rule(name, "UNKNOWN") for name in names]
    forms: list[str] = []
    results = []
    for index, name in enumerate(names):
        if len(points) <= index + 1:
            forms.append("UNKNOWN")
            results.append(_rule(name, "UNKNOWN"))
            continue
        inside = [point for point in fine_swings if points[index].idx <= point.idx <= points[index + 1].idx]
        allow_impulse = kind == "leading" and name in {"w1_internal", "w3_internal", "w5_internal"}
        form = _leg_form(inside, allow_impulse)
        forms.append(form)
        if form in {"3", "5"}:
            results.append(_rule(name, "PASS"))
        elif form == "FAIL":
            results.append(_rule(name, "FAIL"))
        else:
            results.append(_rule(name, "UNKNOWN"))
    if kind == "leading" and len(forms) == 5:
        motive = (forms[0], forms[2], forms[4])
        if all(item in {"3", "5"} for item in motive) and motive not in _LEADING_SEQUENCES:
            results.append(_rule("leading_internal_sequence", "FAIL"))
        elif all(item in {"3", "5"} for item in motive):
            results.append(_rule("leading_internal_sequence", "PASS"))
        else:
            results.append(_rule("leading_internal_sequence", "UNKNOWN"))
    return results


def search_diagonals(
    swings: list[SwingPoint],
    df: pd.DataFrame | None = None,
    *,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    report: dict | None = None,
) -> list[WaveCount]:
    confirmed = swings if df is None else [point for point in swings if point.confirmed_idx is not None and point.confirmed_idx <= len(df) - 1]
    window = confirmed[-MAX_SEARCH_SWINGS:]
    found: dict[tuple, WaveCount] = {}
    checked = 0
    rejected = 0
    skip_hit = False
    primary_stats: dict = {}

    def consider(points: list[SwingPoint]) -> None:
        nonlocal checked, rejected
        for kind in ("leading", "ending"):
            checked += 1
            count = evaluate_diagonal(
                points, window, df, kind=kind, fine_swings=fine_swings, atr=atr,
                symbol=symbol, timeframe=timeframe, degree=degree,
            )
            if report is not None:
                record_primary(primary_stats, "leading_diagonal" if kind == "leading" else "ending_diagonal", count, points=points,
                               none_reason="направление или чередование точек не определено")
            if count is None or count.status == "invalid":
                rejected += 1
                continue
            found[(count.pattern, tuple(point.idx for point in points))] = count

    def walk(start: int, chosen: list[SwingPoint]) -> None:
        nonlocal skip_hit
        consider(chosen)
        if len(chosen) >= 6:
            return
        direction = _direction(chosen)
        if direction is None:
            return
        need = _expected_kinds(direction, len(chosen) + 1)[-1]
        skipped = 0
        for index in range(start, len(window)):
            if window[index].kind != need:
                skipped += 1
                if skipped > MAX_SKIP_PIVOTS:
                    skip_hit = True
                    break
                continue
            walk(index + 1, chosen + [window[index]])
            skipped += 1
            if skipped > MAX_SKIP_PIVOTS:
                skip_hit = True
                break

    for index, point in enumerate(window):
        walk(index + 1, [point])
    ranked = rank_counts(dedupe_counts(list(found.values())), last_price=_last_price(df, window))
    if report is not None:
        report.update({
            "diagonal_candidates_checked": checked,
            "diagonal_candidates_rejected": rejected,
            "diagonal_skip_limit_hit": skip_hit,
            "primary_diagonal": primary_stats,
        })
    return ranked
