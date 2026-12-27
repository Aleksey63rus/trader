"""Коррекции TE. Геометрия не требует абсолютного экстремума. Вложенность — один шаг."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis.fib_te import FibConfig, FibLevel, build_clusters, construction_id, extension_price, fib_tolerance
from analysis.models import WaveCount, guideline_score
from analysis.search_trace import record_primary
from analysis.rules_te import retracement_ratio
from analysis.swing_detector import SwingPoint
from config import (
    CLUSTER_MIN_HITS,
    CLUSTER_WIDTH_ATR,
    FIB_ATR_TOLERANCE,
    FIB_MIN_WAVE_TICKS,
    FIB_TOLERANCE,
    MAX_SEARCH_SWINGS,
    MAX_SKIP_PIVOTS,
    RULES_VERSION,
    TICK_SIZE,
)

_FIB = FibConfig(FIB_TOLERANCE, FIB_MIN_WAVE_TICKS, FIB_ATR_TOLERANCE, CLUSTER_WIDTH_ATR, CLUSTER_MIN_HITS)
# Число урока автора, не допуск программы: расширенная плоскость — откат B больше 105% A.
EXPANDED_FLAT_RETRACE = 1.05
_EXCLUDED = {"combination_candidate", "complex_zigzag"}
_HARD_IMPULSE = {
    "w2_holds_w1_start",
    "w3_exceeds_w1",
    "w4_retraces_less_than_w3",
    "w4_no_overlap_w1",
    "w3_not_shortest",
    "w1_motive_extreme",
    "w3_motive_extreme",
    "w5_motive_extreme",
}


def _rule(name: str, result: str) -> dict[str, str]:
    return {"rule": name, "result": result}


def _no_candidate(reason: list | None, text: str):
    if reason is not None:
        reason.append(text)
    return None


def _kinds(direction: str, n: int) -> list[str]:
    start = "HIGH" if direction == "DOWN" else "LOW"
    other = "LOW" if start == "HIGH" else "HIGH"
    return [start if i % 2 == 0 else other for i in range(n)]


def _passed(price: float, level: float, kind: str) -> bool:
    return price < level if kind == "LOW" else price > level


def _not_beyond(price: float, level: float, kind: str) -> bool:
    return price >= level if kind == "LOW" else price <= level


def _point(point: SwingPoint) -> dict[str, Any]:
    return {
        "idx": point.idx,
        "confirmed_idx": point.confirmed_idx,
        "price": point.price,
        "kind": point.kind,
        "timestamp": str(point.timestamp),
    }


def _count(
    points: list[SwingPoint],
    *,
    pattern: str,
    direction: str,
    status: str,
    rules: list[dict[str, str]],
    current: str,
    current_status: str,
    invalidation_price: float | None,
    invalidation_rule: str | None,
    invalidation_reason: str | None,
    targets: list[dict[str, Any]],
    evidence: list[str],
    symbol: str,
    timeframe: str,
    degree: str,
) -> WaveCount:
    confirmed = status == "complete" and rules and all(item["result"] == "PASS" for item in rules)
    # Попадание в цель здесь не измеряется. Недоступная рекомендация остаётся None, а не нулём.
    score, coverage = guideline_score([(0.30, None), (0.20, None), (0.15, None), (0.15, None), (0.10, None), (0.10, "NOT_APPLICABLE")])
    return WaveCount(
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        pattern=pattern,
        status=status,
        direction=direction,
        structure_confirmed=confirmed,
        points=[_point(point) for point in points],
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


def _targets_for(pattern: str, points: list[SwingPoint], atr: float | None) -> list[dict[str, Any]]:
    levels: list[FibLevel] = []
    if len(points) >= 3 and pattern in {"zigzag", "expanded_flat", "running_flat", "regular_flat", "double_zigzag"}:
        origin, start, end = points[2].price, points[0].price, points[1].price
        if pattern in {"running_flat", "regular_flat"}:
            ratios = (1.0,)
        elif pattern == "expanded_flat":
            ratios = (1.0, 1.618)
        elif pattern == "double_zigzag":
            ratios = (0.618, 1.0, 1.272, 1.618)
        else:
            ratios = (1.0, 1.272, 1.618)
        measurement = construction_id("extension", points[2].idx, points[0].idx, points[1].idx)
        for ratio in ratios:
            levels.append(FibLevel(f"c_ext_{int(ratio * 1000)}", measurement, extension_price(origin, start, end, ratio)))
    width = atr * CLUSTER_WIDTH_ATR if atr and atr > 0 else None
    payload = [{"kind": "level", "id": level.id, "measurement": level.measurement, "price": level.price} for level in levels]
    if width:
        payload.extend({"kind": "cluster", **item} for item in build_clusters(levels, width, CLUSTER_MIN_HITS))
    return payload


def _fit(points: list[SwingPoint], direction: str | None = None) -> str | None:
    if len(points) < 1:
        return None
    if points[0].kind == "LOW":
        found = "UP"
    elif points[0].kind == "HIGH":
        found = "DOWN"
    else:
        return None
    if direction and direction != found:
        return None
    if [point.kind for point in points] != _kinds(found, len(points)):
        return None
    return found


def _closed_break(df: pd.DataFrame | None, direction: str, price: float | None, current: str, after_idx: int) -> bool:
    if df is None or price is None or current not in {"B", "X"} or after_idx + 1 >= len(df):
        return False
    tail = df.iloc[after_idx + 1 :]
    if direction == "DOWN":
        return float(tail["high"].max()) > price
    return float(tail["low"].min()) < price


def evaluate_zigzag(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    check_children: bool = False,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    trace_reason: list | None = None,
) -> WaveCount | None:
    if len(points) > 4:
        return _no_candidate(trace_reason, "лишние опорные точки после C зигзага")
    direction = _fit(points)
    if direction is None:
        return _no_candidate(trace_reason, "число или чередование точек не подходит зигзагу")
    rules: list[dict[str, str]] = []
    failed = False
    if len(points) >= 3:
        kind = points[2].kind
        ok = _not_beyond(points[2].price, points[0].price, kind) and _shadow_holds(df, points[1].idx, points[2].idx, kind, points[0].price)
        rules.append(_rule("b_not_beyond_a_start", "PASS" if ok else "FAIL"))
        failed = not ok
    else:
        rules.append(_rule("b_not_beyond_a_start", "UNKNOWN"))
    if len(points) >= 4:
        ok = _passed(points[3].price, points[1].price, points[3].kind) or _shadow_passes(df, points[2].idx, points[3].idx, points[3].kind, points[1].price)
        rules.append(_rule("c_passes_a_end", "PASS" if ok else "FAIL"))
        failed = failed or not ok
    else:
        rules.append(_rule("c_passes_a_end", "UNKNOWN"))
    rules.extend(_children(points, fine_swings, df, direction, check_children, flat=False))
    failed = failed or any(item["result"] == "FAIL" for item in rules)
    status = "invalid" if failed else ("complete" if len(points) >= 4 else "developing")
    names = {1: "A", 2: "B", 3: "C", 4: "C"}
    current = names[min(len(points), 4)]
    current_status = "complete" if len(points) >= 4 else "developing"
    price = points[0].price if points else None
    if points and _closed_break(df, direction, price, current, points[-1].idx):
        status = "invalid"
        if trace_reason is not None:
            trace_reason.append("закрытая свеча после точки нарушила уровень отмены")
    return _count(
        points,
        pattern="zigzag",
        direction=direction,
        status=status,
        rules=rules,
        current=current,
        current_status=current_status,
        invalidation_price=price,
        invalidation_rule="b_beyond_a_start",
        invalidation_reason="волна B зашла за начало A",
        targets=_targets_for("zigzag", points, atr),
        evidence=["зигзаг: B не заходит за начало A, C проходит конец A"],
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
    )


def evaluate_flat(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    check_children: bool = False,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    trace_reason: list | None = None,
) -> WaveCount | None:
    if len(points) > 4:
        return _no_candidate(trace_reason, "лишние опорные точки после C плоскости")
    direction = _fit(points)
    if direction is None or len(points) < 3:
        return _no_candidate(trace_reason, "недостаточно точек либо их чередование не подходит")
    b_kind = points[2].kind
    b_breaks = _passed(points[2].price, points[0].price, b_kind)
    if not b_breaks:
        return _no_candidate(trace_reason, "B не прошла начало A для расширенной или бегущей плоскости")
    rules = [_rule("b_breaks_a_start", "PASS")]
    retrace = retracement_ratio(points[0].price, points[1].price, points[2].price)
    if retrace is None:
        return _no_candidate(trace_reason, "откат B относительно A не удалось измерить")
    if len(points) < 4:
        rules.append(_rule("c_versus_a_end", "UNKNOWN"))
        if retrace > EXPANDED_FLAT_RETRACE:
            pattern = "expanded_flat"
        else:
            return _no_candidate(trace_reason, "для незавершённой расширенной плоскости откат B не больше 105% A")
        failed = False
    else:
        c_passes = _passed(points[3].price, points[1].price, points[3].kind)
        if c_passes and retrace > EXPANDED_FLAT_RETRACE:
            pattern = "expanded_flat"
            rules.append(_rule("c_passes_a_end", "PASS"))
        elif (not c_passes) and retrace > 1.0:
            pattern = "running_flat"
            rules.append(_rule("c_holds_before_a_end", "PASS"))
        else:
            return _no_candidate(trace_reason, "соотношение B и C не соответствует расширенной или бегущей плоскости")
        failed = False
    rules.extend(_children(points, fine_swings, df, direction, check_children, flat=True))
    failed = failed or any(item["result"] == "FAIL" for item in rules)
    status = "invalid" if failed else ("complete" if len(points) >= 4 else "developing")
    return _count(
        points,
        pattern=pattern,
        direction=direction,
        status=status,
        rules=rules,
        current="C" if len(points) >= 3 else "B",
        current_status="complete" if len(points) >= 4 else "developing",
        invalidation_price=points[1].price if pattern == "running_flat" else None,
        invalidation_rule="c_passes_a_end" if pattern == "running_flat" else "flat_structure",
        invalidation_reason="бегущая плоскость ломается, если C проходит конец A" if pattern == "running_flat" else "B прошла начало A; C должна пройти конец A, чтобы плоскость стала расширенной",
        targets=_targets_for(pattern, points, atr),
        evidence=[
            f"{pattern}: B строго проходит начало A; касание расширенной плоскостью не является",
            _flat_retrace_note(points, pattern),
        ],
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
    )


def _flat_retrace_note(points: list[SwingPoint], pattern: str) -> str:
    retrace = retracement_ratio(points[0].price, points[1].price, points[2].price)
    if retrace is None:
        return "откат B относительно A измерить нельзя"
    if pattern == "expanded_flat" and retrace > EXPANDED_FLAT_RETRACE:
        return "B откатывает больше 105% A: урок автора относит такую плоскость к расширенной"
    if pattern == "running_flat":
        return "B прошла больше 100% A, C не прошла конец A: это бегущая плоскость"
    return "откат B измерен; расширенной плоскость становится только если B больше 105% A и C проходит конец A"


def _near_price(price: float, target: float, wave_length: float, atr: float | None) -> bool | None:
    """Допуск программы для слова «около». Методичка числа не задаёт."""
    tol = fib_tolerance(abs(wave_length), atr, TICK_SIZE, _FIB)
    if tol is None:
        if wave_length <= 0:
            return None
        tol = max(abs(wave_length) * FIB_TOLERANCE, TICK_SIZE)
    return abs(price - target) <= tol


def evaluate_regular_flat(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    check_children: bool = False,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    trace_reason: list | None = None,
) -> WaveCount | None:
    """Обычный флет. Автор считает модель редкой, поэтому приоритет ниже других коррекций."""
    if len(points) > 4:
        return _no_candidate(trace_reason, "лишние опорные точки после C обычной плоскости")
    direction = _fit(points)
    if direction is None or len(points) < 3:
        return _no_candidate(trace_reason, "недостаточно точек либо их чередование не подходит")
    if _passed(points[2].price, points[0].price, points[2].kind):
        return _no_candidate(trace_reason, "B прошла начало A для обычной плоскости")
    retrace = retracement_ratio(points[0].price, points[1].price, points[2].price)
    if retrace is None or retrace < 0.90:
        return _no_candidate(trace_reason, "откат B не измерен или меньше 90% A")
    rules = [
        _rule("b_not_beyond_a_start", "PASS"),
        _rule("b_retraces_ninety", "PASS"),
    ]
    failed = False
    if len(points) < 4:
        rules.append(_rule("c_near_a_end", "UNKNOWN"))
    else:
        near = _near_price(points[3].price, points[1].price, points[1].price - points[0].price, atr)
        if near is None:
            rules.append(_rule("c_near_a_end", "UNKNOWN"))
        elif not near:
            return _no_candidate(trace_reason, "C не находится около конца A в допуске программы")
        else:
            rules.append(_rule("c_near_a_end", "PASS"))
    rules.extend(_children(points, fine_swings, df, direction, check_children, flat=True))
    failed = any(item["result"] == "FAIL" for item in rules)
    status = "invalid" if failed else ("complete" if len(points) >= 4 else "developing")
    if points and _closed_break(df, direction, points[0].price, "B" if len(points) < 4 else "C", points[-1].idx):
        status = "invalid"
        if trace_reason is not None:
            trace_reason.append("закрытая свеча после точки нарушила уровень отмены")
    return _count(
        points,
        pattern="regular_flat",
        direction=direction,
        status=status,
        rules=rules,
        current="C" if len(points) >= 3 else "B",
        current_status="complete" if len(points) >= 4 else "developing",
        invalidation_price=points[0].price,
        invalidation_rule="b_beyond_a_start",
        invalidation_reason="обычный флет ломается, если B проходит начало A",
        targets=_targets_for("regular_flat", points, atr),
        evidence=[
            "обычный флет: B не проходит начало A и откатывает не меньше 90% A",
            "близость C к концу A измерена допуском программы; автор считает модель редкой",
        ],
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
    )


def _children(
    points: list[SwingPoint],
    fine_swings: list[SwingPoint] | None,
    df: pd.DataFrame | None,
    direction: str,
    check_children: bool,
    flat: bool,
) -> list[dict[str, str]]:
    names = (("a_internal", 0, 1), ("b_internal", 1, 2), ("c_internal", 2, 3))
    rules = []
    for name, left, right in names:
        if len(points) <= right:
            rules.append(_rule(name, "UNKNOWN"))
            continue
        if not check_children or fine_swings is None:
            rules.append(_rule(name, "UNKNOWN"))
            continue
        inside = [point for point in fine_swings if points[left].idx <= point.idx <= points[right].idx]
        if name == "b_internal":
            rules.append(_rule(name, _flat_b(inside) if flat else _corrective_leg(inside)))
        elif flat and name == "a_internal":
            rules.append(_rule(name, _flat_a(inside, df)))
        else:
            rules.append(_rule(name, _motive_leg(inside, df, role="A" if name == "a_internal" else "C")))
    return rules


def _motive_leg(points: list[SwingPoint], df: pd.DataFrame | None, role: str = "A") -> str:
    if len(points) < 6:
        return "UNKNOWN"
    from analysis.diagonal_te import evaluate_diagonal
    from analysis.impulse_te import evaluate_impulse

    window = points[:6]
    if window[-1].idx != points[-1].idx:
        return "UNKNOWN"
    checked = evaluate_impulse(window, window, df, fine_swings=None, developing_tail=False, depth=1)
    if checked is None:
        return "UNKNOWN"
    hard = [item for item in checked.rule_results if item["rule"] in _HARD_IMPULSE or item["rule"].endswith("_motive_extreme")]
    if any(item["result"] == "FAIL" for item in hard):
        overlap = any(item["rule"] == "w4_no_overlap_w1" and item["result"] == "FAIL" for item in hard)
        other = any(item["result"] == "FAIL" and item["rule"] != "w4_no_overlap_w1" for item in hard)
        if other or not overlap:
            return "FAIL"
        kind = "leading" if role == "A" else "ending"
        diagonal = evaluate_diagonal(window, window, df, kind=kind, developing_tail=False, depth=1, parent_role=role)
        if diagonal is None or any(item["result"] == "FAIL" for item in diagonal.rule_results):
            return "UNKNOWN"
        return "PASS" if diagonal.structure_confirmed else "UNKNOWN"
    if any(item["result"] == "UNKNOWN" for item in hard):
        return "UNKNOWN"
    return "PASS"


def _shadow_holds(df: pd.DataFrame | None, start_idx: int, end_idx: int, kind: str, level: float) -> bool:
    """Тень волны B или X не проходит начало. Без свечей остаётся проверка точки."""
    if df is None or end_idx < start_idx or end_idx >= len(df):
        return True
    window = df.iloc[start_idx : end_idx + 1]
    if window.empty:
        return True
    if kind == "LOW":
        return float(window["low"].min()) >= level
    return float(window["high"].max()) <= level


def _shadow_passes(df: pd.DataFrame | None, start_idx: int, end_idx: int, kind: str, level: float) -> bool:
    """Тень волны C или Y проходит конец, даже если точка свинга его не отметила."""
    if df is None or end_idx < start_idx or end_idx >= len(df):
        return False
    window = df.iloc[start_idx : end_idx + 1]
    if window.empty:
        return False
    if kind == "LOW":
        return float(window["low"].min()) < level
    return float(window["high"].max()) > level


def _flat_b(points: list[SwingPoint]) -> str:
    """Волна B плоскости — зигзаг, двойной зигзаг или редко плоскость. Треугольник запрещён."""
    if len(points) == 6:
        triangle = evaluate_triangle(points, atr=1.0, check_children=False)
        if triangle is not None and triangle.status == "complete":
            return "FAIL"
    return _corrective_leg(points)


def _flat_a(points: list[SwingPoint], df: pd.DataFrame | None) -> str:
    motive = _motive_leg(points, df)
    if motive == "PASS":
        return "FAIL"
    if len(points) >= 6:
        triangle = evaluate_triangle(points[:6], atr=1.0, check_children=False)
        if triangle is not None and triangle.status == "complete":
            return "FAIL"
    corrective = _corrective_leg(points)
    if corrective == "PASS":
        return "PASS"
    return "UNKNOWN"


def _zigzag_leg(points: list[SwingPoint]) -> str:
    """Только зигзаг, без вложенных детей. Плоскость здесь не подходит."""
    if len(points) < 4:
        return "UNKNOWN"
    # Первые четыре точки не доказывают всё звено, если дальше есть ещё развороты.
    if len(points) > 4:
        return "UNKNOWN"
    zigzag = evaluate_zigzag(points, points, None, check_children=False)
    if zigzag is None:
        return "UNKNOWN"
    if zigzag.status == "invalid":
        return "FAIL"
    return "PASS" if zigzag.status == "complete" else "UNKNOWN"


def _corrective_leg(points: list[SwingPoint]) -> str:
    if len(points) < 4:
        return "UNKNOWN"
    zigzag = _zigzag_leg(points)
    if zigzag == "PASS":
        return "PASS"
    if len(points) > 4:
        return "UNKNOWN"
    flat = evaluate_flat(points, points, None, check_children=False)
    if flat and flat.status == "complete":
        return "PASS"
    regular = evaluate_regular_flat(points, points, None, check_children=False)
    if regular and regular.status == "complete":
        return "PASS"
    if len(points) >= 6:
        triangle = evaluate_triangle(points[:6], atr=1.0, check_children=False)
        if triangle is not None and triangle.status == "complete":
            # Треугольник допустим в B и X. Его собственные подволны на этом шаге не раскрываем.
            return "UNKNOWN"
    return "UNKNOWN"


def _horizontal(left: float, right: float, base: float, atr: float | None) -> str:
    tol = fib_tolerance(abs(base), atr, TICK_SIZE, _FIB)
    if tol is None:
        return "UNKNOWN"
    return "PASS" if abs(left - right) <= tol else "FAIL"


def _double_zigzag_leg(points: list[SwingPoint]) -> str:
    """Звено треугольника может быть двойным зигзагом. Неполный набор точек не отказ."""
    if len(points) < 4:
        return "UNKNOWN"
    if len(points) > 4:
        return "UNKNOWN"
    checked = evaluate_double_zigzag(points, points, None, check_children=False)
    if checked is None:
        return "UNKNOWN"
    if checked.status == "invalid":
        return "FAIL"
    return "PASS" if checked.status == "complete" else "UNKNOWN"


def _triangle_leg(points: list[SwingPoint], *, allow_nested_triangle: bool) -> str:
    """Зигзаг, двойной зигзаг или, в D и E, редкий вложенный треугольник."""
    # Шесть точек с правилами импульса — пятиволновое звено, даже если первые четыре похожи на зигзаг.
    if len(points) >= 6 and _motive_leg(points, None) == "PASS":
        return "FAIL"
    if _zigzag_leg(points) == "PASS" or _double_zigzag_leg(points) == "PASS":
        return "PASS"
    if allow_nested_triangle and len(points) == 6:
        nested = evaluate_triangle(points, atr=1.0, check_children=False)
        if nested is not None and nested.status == "complete":
            return "PASS"
    return "UNKNOWN"


def _triangle_internal(points: list[SwingPoint], fine_swings: list[SwingPoint] | None, check_children: bool) -> str:
    """Звенья треугольника. Нет данных — UNKNOWN. Доказанный импульс внутри звена — FAIL."""
    if not check_children or fine_swings is None or len(points) < 6:
        return "UNKNOWN"
    results = []
    for index, (left, right) in enumerate(zip(points, points[1:])):
        inside = [point for point in fine_swings if left.idx <= point.idx <= right.idx]
        # Карточки D и E допускают вложенный треугольник как редкость.
        results.append(_triangle_leg(inside, allow_nested_triangle=index >= 3))
    if any(item == "FAIL" for item in results):
        return "FAIL"
    if all(item == "PASS" for item in results):
        return "PASS"
    return "UNKNOWN"


def evaluate_triangle(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    check_children: bool = False,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    trace_reason: list | None = None,
) -> WaveCount | None:
    direction = _fit(points)
    if direction is None:
        return _no_candidate(trace_reason, "число или чередование точек не подходит треугольнику")
    rules: list[dict[str, str]] = []
    if len(points) < 6:
        rules.append(_rule("triangle_bounds", "UNKNOWN"))
        kind = "triangle"
        failed = False
    else:
        a, b, c, d, e = points[1], points[2], points[3], points[4], points[5]
        c_beyond = _passed(c.price, a.price, c.kind)
        d_beyond = _passed(d.price, b.price, d.kind)
        e_beyond = _passed(e.price, c.price, e.kind)
        c_holds = _not_beyond(c.price, a.price, c.kind)
        d_holds = _not_beyond(d.price, b.price, d.kind)
        e_holds = _not_beyond(e.price, c.price, e.kind)
        top = _horizontal(d.price, b.price, b.price - a.price, atr)
        bottom = _horizontal(c.price, a.price, b.price - a.price, atr)
        if c_beyond and d_beyond and e_beyond:
            kind = "expanding"
            rules.extend([_rule("c_beyond_a", "PASS"), _rule("d_beyond_b", "PASS"), _rule("e_beyond_c", "PASS")])
            failed = False
        elif c_holds and e_holds and top == "UNKNOWN":
            kind = "ascending"
            rules.extend([_rule("c_not_beyond_a", "PASS"), _rule("e_not_beyond_c", "PASS"), _rule("d_horizontal_b", "UNKNOWN")])
            failed = False
        elif c_holds and e_holds and top == "PASS":
            kind = "ascending"
            rules.extend([_rule("c_not_beyond_a", "PASS"), _rule("e_not_beyond_c", "PASS"), _rule("d_horizontal_b", top)])
            failed = False
        elif d_holds and e_holds and bottom == "PASS" and _passed(b.price, d.price, "HIGH" if d.kind == "HIGH" else "LOW"):
            kind = "descending"
            rules.extend([
                _rule("d_not_beyond_b", "PASS"),
                _rule("c_horizontal_a", bottom),
                _rule("descending_mirror", "PASS"),
            ])
            failed = False
        elif c_holds and d_holds and e_holds:
            kind = "symmetric"
            rules.extend([_rule("c_not_beyond_a", "PASS"), _rule("d_not_beyond_b", "PASS"), _rule("e_not_beyond_c", "PASS")])
            failed = False
        elif top == "UNKNOWN" or bottom == "UNKNOWN":
            kind = "triangle"
            rules.append(_rule("horizontal_boundary", "UNKNOWN"))
            failed = False
        else:
            return _no_candidate(trace_reason, "границы не соответствуют распознаваемым видам треугольника")
        internal = _triangle_internal(points, fine_swings, check_children)
        rules.append(_rule("triangle_internal", internal))
        failed = failed or internal == "FAIL"
    evidence = [f"треугольник {kind}", "нисходящий треугольник — зеркало восходящего, не отдельная цитата TE" if kind == "descending" else "тип по правилам TE"]
    if len(points) >= 3 and _passed(points[2].price, points[0].price, points[2].kind):
        evidence.append("бегущий треугольник: волна B проходит начало A; остальные границы те же")
    evidence.append("правило одной сложной подволны не применяется: автор считает его спорным")
    status = "complete" if len(points) >= 6 and not failed else "developing"
    current = "ABCDE"[min(len(points), 5) - 1] if points else "A"
    return _count(
        points,
        pattern="triangle",
        direction=direction,
        status=status if not failed else "invalid",
        rules=rules,
        current=current,
        current_status="complete" if len(points) >= 6 else "developing",
        invalidation_price=points[1].price if len(points) > 1 else None,
        invalidation_rule=f"triangle_{kind}",
        invalidation_reason="нарушение границ выбранного типа треугольника",
        targets=[],
        evidence=evidence,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
    )


def evaluate_double_zigzag(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    check_children: bool = False,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    trace_reason: list | None = None,
) -> WaveCount | None:
    # Поиск продолжает ветвь до шести точек для треугольника. Правила W–X–Y
    # проверяют только первые три звена и не объясняют более поздний конец.
    if len(points) > 4:
        return _no_candidate(trace_reason, "лишние опорные точки после Y двойного зигзага")
    direction = _fit(points)
    if direction is None:
        return _no_candidate(trace_reason, "число или чередование точек не подходит двойному зигзагу")
    rules = []
    failed = False
    if len(points) >= 3:
        ok = _not_beyond(points[2].price, points[0].price, points[2].kind) and _shadow_holds(
            df, points[1].idx, points[2].idx, points[2].kind, points[0].price
        )
        rules.append(_rule("x_not_beyond_w_start", "PASS" if ok else "FAIL"))
        failed = not ok
    else:
        rules.append(_rule("x_not_beyond_w_start", "UNKNOWN"))
    if len(points) >= 4:
        ok = _passed(points[3].price, points[1].price, points[3].kind) or _shadow_passes(
            df, points[2].idx, points[3].idx, points[3].kind, points[1].price
        )
        rules.append(_rule("y_passes_w_end", "PASS" if ok else "FAIL"))
        failed = failed or not ok
    else:
        rules.append(_rule("y_passes_w_end", "UNKNOWN"))
    if check_children and fine_swings and len(points) >= 4:
        rules.append(_rule("w_is_zigzag", _zigzag_leg([p for p in fine_swings if points[0].idx <= p.idx <= points[1].idx])))
        rules.append(_rule("x_is_correction", _corrective_leg([p for p in fine_swings if points[1].idx <= p.idx <= points[2].idx])))
        rules.append(_rule("y_is_zigzag", _zigzag_leg([p for p in fine_swings if points[2].idx <= p.idx <= points[3].idx])))
        failed = failed or any(item["result"] == "FAIL" for item in rules if item["rule"] in {"w_is_zigzag", "y_is_zigzag"})
    else:
        rules.extend([
            _rule("w_is_zigzag", "UNKNOWN"),
            _rule("x_is_correction", "UNKNOWN"),
            _rule("y_is_zigzag", "UNKNOWN"),
        ])
    status = "invalid" if failed else ("complete" if len(points) >= 4 else "developing")
    current = "Y" if len(points) >= 4 else "WXY"[min(len(points), 3) - 1]
    if points and _closed_break(df, direction, points[0].price, current, points[-1].idx):
        status = "invalid"
        if trace_reason is not None:
            trace_reason.append("закрытая свеча после точки нарушила уровень отмены")
    return _count(
        points,
        pattern="double_zigzag",
        direction=direction,
        status=status,
        rules=rules,
        current=current,
        current_status="complete" if len(points) >= 4 else "developing",
        invalidation_price=points[0].price,
        invalidation_rule="x_beyond_w_start",
        invalidation_reason="волна X зашла за начало W",
        targets=_targets_for("double_zigzag", points, atr),
        evidence=["двойной зигзаг W-X-Y"],
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
    )


def mark_combination(points: list[SwingPoint]) -> WaveCount | None:
    """Предварительная комбинация. Не подтверждённая модель и не участник primary."""
    direction = _fit(points)
    if direction is None or len(points) < 4:
        return None
    if evaluate_zigzag(points[:4], check_children=False) and evaluate_zigzag(points[:4], check_children=False).status == "complete":
        return None
    flat = evaluate_flat(points[:4], check_children=False)
    if flat and flat.status == "complete":
        return None
    regular = evaluate_regular_flat(points[:4], check_children=False)
    if regular and regular.status == "complete":
        return None
    return _count(
        points[:4],
        pattern="combination_candidate",
        direction=direction,
        status="developing",
        rules=[_rule("combination_unclassified", "UNKNOWN")],
        current="Y",
        current_status="developing",
        invalidation_price=None,
        invalidation_rule="combination_unclassified",
        invalidation_reason="комбинация ещё не разобрана до класса каталога",
        targets=[],
        evidence=["combination_candidate не выпускает сигнал"],
        symbol="",
        timeframe="D",
        degree="intermediate",
    )


def search_corrections(
    swings: list[SwingPoint],
    df: pd.DataFrame | None = None,
    *,
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    check_children: bool = False,
    report: dict | None = None,
) -> list[WaveCount]:
    from analysis.impulse_te import dedupe_counts, rank_counts

    confirmed = swings if df is None else [p for p in swings if p.confirmed_idx is not None and p.confirmed_idx <= len(df) - 1]
    window = confirmed[-MAX_SEARCH_SWINGS:]
    found: dict[tuple, WaveCount] = {}
    checked = 0
    rejected = 0
    skip_hit = False
    primary_stats: dict = {}

    def consider(points: list[SwingPoint]) -> None:
        nonlocal checked, rejected
        for model, builder in (
            ("zigzag", evaluate_zigzag),
            ("flat", evaluate_flat),
            ("regular_flat", evaluate_regular_flat),
            ("double_zigzag", evaluate_double_zigzag),
            ("triangle", evaluate_triangle),
        ):
            checked += 1
            reason: list[str] = []
            count = builder(points, window, df, fine_swings=fine_swings, atr=atr, check_children=check_children,
                            symbol=symbol, timeframe=timeframe, degree=degree, trace_reason=reason)
            if report is not None:
                record_primary(primary_stats, model, count, points=points,
                               none_reason=reason[0] if reason else "причина не записана",
                               invalid_reason=reason[0] if count is not None and reason else None)
            if count is None or count.status == "invalid":
                rejected += 1
                continue
            found[(count.pattern, tuple(point.idx for point in points))] = count
        if len(points) >= 4:
            combo = mark_combination(points)
            if combo is not None:
                found[("combination_candidate", tuple(point.idx for point in points[:4]))] = combo

    def walk(start: int, chosen: list[SwingPoint]) -> None:
        nonlocal skip_hit
        consider(chosen)
        if len(chosen) >= 6:
            return
        direction = _fit(chosen)
        if direction is None:
            return
        need = _kinds(direction, len(chosen) + 1)[-1]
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
    ranked = rank_counts(dedupe_counts(list(found.values())), last_price=float(df["close"].iloc[-1]) if df is not None and len(df) else None)
    if report is not None:
        report.update(
            {
                "correction_candidates_checked": checked,
                "correction_candidates_rejected": rejected,
                "correction_skip_limit_hit": skip_hit,
                "primary_corrections": primary_stats,
            }
        )
    return ranked


def corrective_probe(start: SwingPoint, end: SwingPoint, fine_swings: list[SwingPoint] | None, *, allow_triangle: bool) -> str:
    """Быстрая проверка слота во время перебора. Полный разбор делается для отобранных гипотез."""
    if fine_swings is None:
        return "UNKNOWN"
    inside = [point for point in fine_swings if start.idx <= point.idx <= end.idx]
    if allow_triangle or len(inside) != 6:
        return "UNKNOWN"
    triangle = evaluate_triangle(inside, atr=1.0)
    zigzag = evaluate_zigzag(inside[:4], check_children=False)
    if triangle is not None and triangle.status == "complete" and not (zigzag is not None and zigzag.status == "complete"):
        return "FAIL"
    return "UNKNOWN"


def correction_slot(start: SwingPoint, end: SwingPoint, fine_swings: list[SwingPoint] | None, df: pd.DataFrame | None, *, allow_triangle: bool, atr: float | None) -> str:
    """Результат для волны 2 или 4 импульса. Треугольник в волне 2 запрещён."""
    if fine_swings is None:
        return "UNKNOWN"
    inside = [point for point in fine_swings if start.idx <= point.idx <= end.idx]
    if len(inside) < 4:
        return "UNKNOWN"
    found = search_corrections(inside, df, fine_swings=inside, atr=atr, check_children=True)
    live = [item for item in found if item.status in {"complete", "developing"} and item.pattern not in _EXCLUDED]
    complete = [item for item in live if item.status == "complete"]
    if not allow_triangle and complete and all(item.pattern == "triangle" for item in complete):
        return "FAIL"
    usable = [item for item in (complete or live) if allow_triangle or item.pattern != "triangle"]
    if any(item.structure_confirmed for item in usable):
        return "PASS"
    if usable or live:
        return "UNKNOWN"
    return "UNKNOWN"
