"""Импульс TE: правила, интервалы, частичные счета и ограниченный поиск."""
from __future__ import annotations

from math import isfinite
from typing import Any

import pandas as pd

from analysis.fib_te import (
    FibLevel,
    build_clusters,
    construction_id,
    extension_price,
    retracement_price,
)
from analysis.models import WaveCount, guideline_score
from analysis.search_trace import record_primary
from analysis.rules_te import channel_unavailable, pct_length, retracement_ratio, wave3_not_shortest
from analysis.swing_detector import SwingPoint
from analysis.visible_count import FINISHED_VISIBLE, visible_wave_count
from config import (
    CLUSTER_MIN_HITS,
    CLUSTER_WIDTH_ATR,
    MAX_HYPOTHESES,
    MAX_SEARCH_SWINGS,
    MAX_SKIP_PIVOTS,
    PATTERN_PRIORITY,
    RULES_VERSION,
    TICK_SIZE,
)


def _rule(name: str, result: str) -> dict[str, str]:
    return {"rule": name, "result": result}


def _point_dict(point: SwingPoint) -> dict[str, Any]:
    return {
        "idx": point.idx,
        "confirmed_idx": point.confirmed_idx,
        "price": point.price,
        "kind": point.kind,
        "timestamp": str(point.timestamp),
    }


def _direction(points: list[SwingPoint]) -> str | None:
    if not points:
        return None
    if points[0].kind == "LOW":
        return "UP"
    if points[0].kind == "HIGH":
        return "DOWN"
    return None


def _expected_kinds(direction: str, n: int) -> list[str]:
    start = "LOW" if direction == "UP" else "HIGH"
    other = "HIGH" if start == "LOW" else "LOW"
    return [start if i % 2 == 0 else other for i in range(n)]


def _interval_extreme(
    df: pd.DataFrame | None,
    swings: list[SwingPoint],
    start_idx: int,
    end_idx: int,
    want_high: bool,
) -> float | None:
    if end_idx < start_idx:
        return None
    if df is not None and len(df) > end_idx:
        window = df.iloc[start_idx : end_idx + 1]
        if window.empty:
            return None
        return float(window["high"].max() if want_high else window["low"].min())
    prices = [p.price for p in swings if start_idx <= p.idx <= end_idx]
    if not prices:
        return None
    return max(prices) if want_high else min(prices)


def _wave_ranges(
    points: list[SwingPoint],
    swings: list[SwingPoint],
    df: pd.DataFrame | None,
    last_idx: int,
) -> list[dict[str, float]]:
    ranges: list[dict[str, float]] = []
    for i in range(len(points) - 1):
        high = _interval_extreme(df, swings, points[i].idx, points[i + 1].idx, True)
        low = _interval_extreme(df, swings, points[i].idx, points[i + 1].idx, False)
        ranges.append({"wave": float(i + 1), "high": high or points[i].price, "low": low or points[i].price})
    if points and points[-1].idx < last_idx:
        high = _interval_extreme(df, swings, points[-1].idx, last_idx, True)
        low = _interval_extreme(df, swings, points[-1].idx, last_idx, False)
        ranges.append(
            {
                "wave": float(len(points)),
                "high": high or points[-1].price,
                "low": low or points[-1].price,
            }
        )
    return ranges


def _cmp_beyond(direction: str, price: float, level: float, strict: bool) -> bool:
    if direction == "UP":
        return price > level if strict else price >= level
    return price < level if strict else price <= level


def _enters_zone(direction: str, extreme: float, level: float) -> bool:
    """Касание уровня уже считается заходом в зону."""
    if direction == "UP":
        return extreme <= level
    return extreme >= level


def evaluate_impulse(
    points: list[SwingPoint],
    swings: list[SwingPoint] | None = None,
    df: pd.DataFrame | None = None,
    *,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    fine_swings: list[SwingPoint] | None = None,
    atr: float | None = None,
    developing_tail: bool = True,
    depth: int = 0,
) -> WaveCount | None:
    """Проверяет префикс ортодоксальных точек. None — это не кандидат импульса."""
    if not points:
        return None
    direction = _direction(points)
    if direction is None or [p.kind for p in points] != _expected_kinds(direction, len(points)):
        return None
    swings = swings or points
    last_idx = int(df.index[-1]) if df is not None and not isinstance(df.index, pd.RangeIndex) else (
        len(df) - 1 if df is not None else max(p.idx for p in swings)
    )
    if df is not None:
        last_idx = len(df) - 1
    complete = len(points) == 6
    ranges = _wave_ranges(points, swings, df, last_idx if developing_tail else points[-1].idx)
    rules: list[dict[str, str]] = []
    failed = False

    def add(name: str, result: str) -> None:
        nonlocal failed
        rules.append(_rule(name, result))
        if result == "FAIL":
            failed = True

    # Экстремум интервала требуется только для движущих волн импульса 1, 3 и 5.
    # Волны 2 и 4 проверяются правилами границ TE: коррекция может закончиться не на абсолютном экстремуме.
    for wave_no in (1, 3, 5):
        if len(points) <= wave_no:
            continue
        wave = ranges[wave_no - 1]
        end = points[wave_no]
        if end.kind == "HIGH" and wave["high"] > end.price + 1e-9:
            add(f"w{wave_no}_motive_extreme", "FAIL")
        elif end.kind == "LOW" and wave["low"] < end.price - 1e-9:
            add(f"w{wave_no}_motive_extreme", "FAIL")
        else:
            add(f"w{wave_no}_motive_extreme", "PASS")

    tail = ranges[-1] if ranges and int(ranges[-1]["wave"]) == len(points) else None

    # Волна 2 не заходит за начало волны 1. Касание допустимо.
    if len(points) >= 3:
        w2 = ranges[1]
        extreme = w2["low"] if direction == "UP" else w2["high"]
        orthodox_ok = _cmp_beyond(direction, points[2].price, points[0].price, strict=False)
        interval_ok = _cmp_beyond(direction, extreme, points[0].price, strict=False)
        add("w2_holds_w1_start", "PASS" if orthodox_ok and interval_ok else "FAIL")
    elif len(points) == 2 and developing_tail and tail is not None:
        extreme = tail["low"] if direction == "UP" else tail["high"]
        add("w2_holds_w1_start", "PASS" if _cmp_beyond(direction, extreme, points[0].price, strict=False) else "FAIL")
    else:
        add("w2_holds_w1_start", "UNKNOWN")

    # Волна 3 проходит конец волны 1. Нужен строгий выход.
    if len(points) >= 4:
        w3 = ranges[2]
        extreme = w3["high"] if direction == "UP" else w3["low"]
        orthodox_ok = _cmp_beyond(direction, points[3].price, points[1].price, strict=True)
        interval_ok = _cmp_beyond(direction, extreme, points[1].price, strict=True)
        add("w3_exceeds_w1", "PASS" if orthodox_ok and interval_ok else "FAIL")
    elif len(points) == 3 and developing_tail and tail is not None:
        extreme = tail["high"] if direction == "UP" else tail["low"]
        # Пока волна 3 строится, непробой ещё не отказ.
        add("w3_exceeds_w1", "PASS" if _cmp_beyond(direction, extreme, points[1].price, strict=True) else "UNKNOWN")
    else:
        add("w3_exceeds_w1", "UNKNOWN")

    # Волна 4 откатывает меньше 100% волны 3. Ровно 100% — отказ.
    if len(points) >= 5:
        w4 = ranges[3]
        extreme = w4["low"] if direction == "UP" else w4["high"]
        orthodox_ok = _cmp_beyond(direction, points[4].price, points[2].price, strict=True)
        interval_ok = _cmp_beyond(direction, extreme, points[2].price, strict=True)
        add("w4_retraces_less_than_w3", "PASS" if orthodox_ok and interval_ok else "FAIL")
    elif len(points) == 4 and developing_tail and tail is not None:
        extreme = tail["low"] if direction == "UP" else tail["high"]
        add(
            "w4_retraces_less_than_w3",
            "FAIL" if not _cmp_beyond(direction, extreme, points[2].price, strict=True) else "UNKNOWN",
        )
    else:
        add("w4_retraces_less_than_w3", "UNKNOWN")

    overlap = False
    if len(points) >= 5:
        w4 = ranges[3]
        extreme = w4["low"] if direction == "UP" else w4["high"]
        overlap = _enters_zone(direction, points[4].price, points[1].price) or _enters_zone(direction, extreme, points[1].price)
        add("w4_no_overlap_w1", "FAIL" if overlap else "PASS")
    elif len(points) == 4 and developing_tail and tail is not None:
        extreme = tail["low"] if direction == "UP" else tail["high"]
        overlap = _enters_zone(direction, extreme, points[1].price)
        add("w4_no_overlap_w1", "FAIL" if overlap else "UNKNOWN")
    else:
        add("w4_no_overlap_w1", "UNKNOWN")

    l1 = pct_length(points[0].price, points[1].price) if len(points) >= 2 else None
    l3 = pct_length(points[2].price, points[3].price) if len(points) >= 4 else None
    l5 = pct_length(points[4].price, points[5].price) if len(points) >= 6 else None
    if len(points) >= 2 and (l1 is None or (len(points) >= 4 and l3 is None) or (len(points) >= 6 and l5 is None)):
        add("w3_not_shortest", "FAIL")
        failed = True
    else:
        add("w3_not_shortest", wave3_not_shortest(l1, l3, l5) if len(points) >= 4 else "UNKNOWN")

    truncated = False
    truncation_confirmed = False
    if complete:
        if direction == "UP":
            truncated = points[5].price <= points[3].price
        else:
            truncated = points[5].price >= points[3].price
        add("truncation_only_after_w5", "PASS")
    else:
        add("truncation_only_after_w5", "UNKNOWN")

    internals = _internal_structure(points, fine_swings, df, direction, depth)
    for item in internals:
        add(item["rule"], item["result"])
    w5_internal = next((item["result"] for item in internals if item["rule"] == "w5_internal"), "UNKNOWN")
    truncation_confirmed = bool(truncated and w5_internal == "PASS")

    visible = visible_wave_count(points, swings)
    unfinished_visible = bool(
        complete and visible is not None and visible not in FINISHED_VISIBLE
    )
    if unfinished_visible:
        complete = False

    if failed and not overlap:
        status = "invalid"
    elif complete:
        status = "complete"
    else:
        status = "developing"

    # Перекрытие не делает обычный импульс. Диагональ на этом этапе ещё не проверяется.
    overlap_exception = bool(overlap and complete and not any(
        r["rule"] != "w4_no_overlap_w1" and r["result"] == "FAIL" for r in rules
    ))
    if overlap and not overlap_exception:
        status = "invalid"

    structure_confirmed = (
        status == "complete"
        and not overlap_exception
        and all(r["result"] == "PASS" for r in rules if r["rule"] != "truncation_only_after_w5")
    )

    current_wave, current_status, evidence = _current_wave(points, complete)
    if visible is not None:
        if visible == 1:
            evidence.append("видима одна направленная палка: это завершённый импульс, внутренние волны не дробятся")
        elif visible in FINISHED_VISIBLE:
            evidence.append(f"видимых волн {visible}: завершённый импульс считают как 5, 9, 13 или 17")
        elif unfinished_visible:
            evidence.append(
                f"видимых волн {visible}: это не 5, 9, 13 или 17, импульс ещё не завершён"
            )
    if complete:
        evidence.append("подтверждённый свинг завершает геометрию волны 5, но не её внутренний состав")
    if truncated and not truncation_confirmed:
        evidence.append("усечение предварительно: это геометрическая классификация, внутренний состав волны 5 не подтверждён")
    invalidation_price, invalidation_rule, invalidation_reason = _invalidation(points, direction, current_wave, complete)
    targets = _targets(points, direction, atr)
    guidelines, score, coverage = _guidelines(points, direction, targets, df, atr)

    if developing_tail and not complete and df is not None and invalidation_price is not None and status != "invalid":
        if _tail_breaks_invalidation(df, points[-1].idx, direction, current_wave, invalidation_price):
            status = "invalid"
            structure_confirmed = False
            invalidation_reason = (invalidation_reason or "") + "; закрытая свеча нарушила цену отмены"

    return WaveCount(
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        pattern="impulse",
        status=status,
        direction=direction,
        structure_confirmed=structure_confirmed,
        truncated=truncated,
        truncation_confirmed=truncation_confirmed,
        overlap_exception=overlap_exception,
        points=[_point_dict(p) for p in points],
        wave_ranges=ranges,
        rule_results=rules,
        guidelines_hit=guidelines,
        score=score,
        score_coverage=coverage,
        invalidation_price=invalidation_price,
        invalidation_rule=invalidation_rule,
        invalidation_reason=invalidation_reason,
        targets=targets,
        rules_version=RULES_VERSION,
        current_wave=current_wave,
        current_wave_status=current_status,
        position_evidence=evidence,
    )


def _internal_structure(
    points: list[SwingPoint],
    fine_swings: list[SwingPoint] | None,
    df: pd.DataFrame | None,
    direction: str,
    depth: int = 0,
) -> list[dict[str, str]]:
    """Один уровень вниз. depth>0 не вызывает коррекции, чтобы не зациклить импульс и коррекцию."""
    results = []
    labels = [("w1_internal", 0, 1, "motive"), ("w2_internal", 1, 2, "corrective"),
              ("w3_internal", 2, 3, "impulse"), ("w4_internal", 3, 4, "corrective"),
              ("w5_internal", 4, 5, "motive")]
    for name, a, b, kind in labels:
        if len(points) <= b:
            results.append(_rule(name, "UNKNOWN"))
            continue
        if kind == "corrective":
            if depth > 0 or fine_swings is None:
                results.append(_rule(name, "UNKNOWN"))
                continue
            from analysis.corrections_te import corrective_probe

            results.append(_rule(name, corrective_probe(
                points[a], points[b], fine_swings, allow_triangle=(name != "w2_internal"),
            )))
            continue
        if fine_swings is None:
            results.append(_rule(name, "UNKNOWN"))
            continue
        inside = [p for p in fine_swings if points[a].idx <= p.idx <= points[b].idx]
        child_direction = direction if (b % 2 == 1) else ("DOWN" if direction == "UP" else "UP")
        child = _child_impulse(inside, df, child_direction)
        if child == "PASS":
            results.append(_rule(name, "PASS"))
            continue
        if kind == "motive":
            results.append(_rule(name, _motive_or_diagonal(inside, name)))
            continue
        results.append(_rule(name, "FAIL" if child == "FAIL" else "UNKNOWN"))
    return results


def _child_impulse(points: list[SwingPoint], df: pd.DataFrame | None, direction: str) -> str:
    if len(points) < 6:
        return "UNKNOWN"
    window = points[:6] if points[0].kind == ("LOW" if direction == "UP" else "HIGH") else points[1:7]
    if len(window) < 6 or window[-1].idx != points[-1].idx:
        return "UNKNOWN"
    checked = evaluate_impulse(window, window, df, fine_swings=None, developing_tail=False, depth=1)
    if checked is None:
        return "UNKNOWN"
    hard = [r for r in checked.rule_results if not r["rule"].endswith("_internal")]
    if any(r["result"] == "FAIL" for r in hard):
        return "FAIL"
    if any(r["result"] == "UNKNOWN" for r in hard if r["rule"] in {"w2_holds_w1_start", "w3_exceeds_w1", "w4_retraces_less_than_w3", "w4_no_overlap_w1", "w3_not_shortest"}):
        return "UNKNOWN"
    return "PASS"


def _motive_or_diagonal(points: list[SwingPoint], rule_name: str) -> str:
    """Волна 1 допускает начальную диагональ, волна 5 — конечную. Иной отказ импульса диагональю не становится."""
    if len(points) < 6:
        return "UNKNOWN"
    checked = evaluate_impulse(points[:6], points[:6], None, fine_swings=None, developing_tail=False, depth=1)
    if checked is None:
        return "UNKNOWN"
    hard = [item for item in checked.rule_results if not item["rule"].endswith("_internal")]
    overlap = any(item["rule"] == "w4_no_overlap_w1" and item["result"] == "FAIL" for item in hard)
    other_fail = any(item["result"] == "FAIL" and item["rule"] != "w4_no_overlap_w1" for item in hard)
    if other_fail:
        return "FAIL" if rule_name == "w3_internal" else "UNKNOWN"
    if not overlap:
        return "UNKNOWN"
    from analysis.diagonal_te import evaluate_diagonal

    kind = "leading" if rule_name == "w1_internal" else "ending"
    role = "1" if kind == "leading" else "5"
    diagonal = evaluate_diagonal(points[:6], points[:6], None, kind=kind, developing_tail=False, depth=1, parent_role=role)
    if diagonal is None or any(item["result"] == "FAIL" for item in diagonal.rule_results):
        return "UNKNOWN"
    return "PASS" if diagonal.structure_confirmed else "UNKNOWN"


def _current_wave(points: list[SwingPoint], complete: bool) -> tuple[str, str, list[str]]:
    n = len(points)
    evidence = ["структура отобрана правилами TE", "номер волны не взят из одного уровня Фибоначчи"]
    if n <= 1:
        return "1", "developing", evidence + ["есть только начало импульса"]
    if n == 2:
        return "2", "developing", evidence + ["волна 1 завершена подтверждённой точкой"]
    if n == 3:
        return "3", "developing", evidence + ["волна 2 завершена, волна 3 ещё строится"]
    if n == 4:
        return "4", "developing", evidence + ["волна 3 завершена, волна 4 ещё строится"]
    if n == 5:
        return "5", "developing", evidence + ["волна 4 завершена, волна 5 ещё строится"]
    if complete:
        return "5", "complete", evidence + ["пять волн завершены"]
    if n >= 6:
        return "5", "developing", evidence + ["ортодоксальные точки волны 5 есть, импульс ещё не завершён"]
    return "unknown", "developing", evidence


def _tail_breaks_invalidation(
    df: pd.DataFrame,
    after_idx: int,
    direction: str,
    current_wave: str,
    invalidation_price: float,
) -> bool:
    """Все закрытые бары после ортодоксальной точки. Возврат цены гипотезу не восстанавливает."""
    start = after_idx + 1
    if start >= len(df):
        return False
    tail = df.iloc[start:]
    high = float(tail["high"].max())
    low = float(tail["low"].min())
    if current_wave == "4":
        return low <= invalidation_price if direction == "UP" else high >= invalidation_price
    if current_wave in {"2", "3", "5"}:
        return low < invalidation_price if direction == "UP" else high > invalidation_price
    return False


def _invalidation(
    points: list[SwingPoint],
    direction: str,
    current_wave: str,
    complete: bool,
) -> tuple[float | None, str | None, str | None]:
    if current_wave == "2" and points:
        return points[0].price, "w2_beyond_w1_start", "волна 2 зашла за начало волны 1"
    if current_wave == "3" and len(points) >= 3:
        return points[2].price, "w3_breaks_w2_end", "цена вернулась за конец волны 2"
    if current_wave == "4" and len(points) >= 2:
        return points[1].price, "w4_enters_w1", "волна 4 зашла в зону волны 1"
    if current_wave == "5" and len(points) >= 5:
        return points[4].price, "w5_breaks_w4_end", "волна 5 вернулась за конец волны 4"
    if complete and len(points) >= 5:
        return points[4].price, "w3_shortest", "после волны 5 проверяется правило самой короткой волны 3"
    return None, None, None


def _targets(points: list[SwingPoint], direction: str, atr: float | None) -> list[dict[str, Any]]:
    levels: list[FibLevel] = []
    if len(points) >= 2:
        measurement = construction_id("retracement", points[0].idx, points[1].idx)
        for ratio, name in ((0.5, "w2_ret_500"), (0.618, "w2_ret_618"), (0.786, "w2_ret_786")):
            levels.append(FibLevel(name, measurement, retracement_price(points[0].price, points[1].price, ratio)))
    if len(points) >= 3:
        measurement = construction_id("extension", points[2].idx, points[0].idx, points[1].idx)
        for ratio, name in ((1.618, "w3_ext_1618"), (2.0, "w3_ext_200"), (2.618, "w3_ext_2618")):
            levels.append(FibLevel(name, measurement, extension_price(points[2].price, points[0].price, points[1].price, ratio)))
    if len(points) >= 4:
        measurement = construction_id("retracement", points[2].idx, points[3].idx)
        for ratio, name in ((0.382, "w4_ret_382"), (0.5, "w4_ret_500")):
            levels.append(FibLevel(name, measurement, retracement_price(points[2].price, points[3].price, ratio)))
    if len(points) >= 5:
        measurement = construction_id("extension", points[4].idx, points[0].idx, points[1].idx)
        for ratio, name in ((0.618, "w5_ext_618"), (0.786, "w5_ext_786"), (1.0, "w5_ext_100"), (1.618, "w5_ext_1618")):
            levels.append(FibLevel(name, measurement, extension_price(points[4].price, points[0].price, points[1].price, ratio)))
        if len(points) >= 4:
            measurement = construction_id("extension", points[4].idx, points[0].idx, points[3].idx)
            levels.append(FibLevel("w5_from_03_618", measurement, extension_price(points[4].price, points[0].price, points[3].price, 0.618)))
    width = (atr * CLUSTER_WIDTH_ATR) if atr and atr > 0 else None
    clusters = build_clusters(levels, width, CLUSTER_MIN_HITS) if width else []
    payload = [{"kind": "level", "id": level.id, "measurement": level.measurement, "price": level.price} for level in levels]
    for cluster in clusters:
        payload.append({"kind": "cluster", **cluster})
    return payload


def _guidelines(
    points: list[SwingPoint],
    direction: str,
    targets: list[dict[str, Any]],
    df: pd.DataFrame | None,
    atr: float | None,
) -> tuple[list[dict[str, str]], float | None, float | None]:
    fib_hit: float | None = None
    clusters = [t for t in targets if t.get("kind") == "cluster"]
    if clusters and points:
        price = points[-1].price
        fib_hit = 1.0 if any(c["low"] <= price <= c["high"] for c in clusters) else 0.0
    elif points and atr is not None and isfinite(atr * CLUSTER_WIDTH_ATR) and atr * CLUSTER_WIDTH_ATR > 0:
        # При доступной ширине и достаточном числе построений отсутствие
        # кластера известно; при недостатке исходных данных оно неизвестно.
        measurements = {
            level["measurement"]
            for level in targets
            if level.get("kind") == "level"
            and level.get("measurement")
            and isinstance(level.get("price"), (int, float))
            and isfinite(level["price"])
        }
        if len(measurements) >= CLUSTER_MIN_HITS:
            fib_hit = 0.0
    channel_hit: float | None = None
    if len(points) >= 6 and not channel_unavailable(points[2].idx, points[4].idx):
        slope = (points[4].price - points[2].price) / (points[4].idx - points[2].idx)
        base = points[2].price + slope * (points[5].idx - points[2].idx)
        channel_hit = 1.0 if abs(points[5].price - base) <= max(abs(points[1].price - points[0].price) * 0.15, TICK_SIZE) else 0.0
    volume_hit: float | None = None
    if df is not None and "volume" in df.columns and len(points) >= 6:
        w3 = df["volume"].iloc[points[2].idx : points[3].idx + 1]
        w5 = df["volume"].iloc[points[4].idx : points[5].idx + 1]
        if len(w3) and len(w5) and float(w3.mean()) > 0:
            volume_hit = 1.0 if float(w3.mean()) >= float(w5.mean()) else 0.0
    parts: list[tuple[float, float | None | str]] = [
        (0.30, fib_hit),
        (0.20, None),  # чередование формы волн 2 и 4 станет доступно после каталога коррекций
        (0.15, channel_hit),
        (0.15, None),  # MACD/AO — этап D
        (0.10, volume_hit),
        (0.10, "NOT_APPLICABLE"),  # один таймфрейм: htf исключён из применимых
    ]
    # Для режима одного ТФ htf не должен входить в покрытие. guideline_score уже отбрасывает NOT_APPLICABLE.
    score, coverage = guideline_score(parts)
    hits = [
        {"name": "fib_cluster", "result": "UNKNOWN" if fib_hit is None else ("PASS" if fib_hit else "FAIL")},
        {"name": "alternation", "result": "UNKNOWN"},
        {"name": "channel", "result": "UNKNOWN" if channel_hit is None else ("PASS" if channel_hit else "FAIL")},
        {"name": "oscillator", "result": "UNKNOWN"},
        {"name": "volume", "result": "UNKNOWN" if volume_hit is None else ("PASS" if volume_hit else "FAIL")},
        {"name": "htf_alignment", "result": "NOT_APPLICABLE"},
    ]
    return hits, score, coverage


def search_impulses(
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
    """
    Ограниченный перебор. Ортодоксальные точки могут пропускать до MAX_SKIP_PIVOTS
    промежуточных свингов; пропущенные точки остаются внутри интервала волны.
    """
    confirmed = [p for p in swings if p.confirmed_idx is None or (df is None) or p.confirmed_idx < len(df)]
    if df is not None:
        confirmed = [p for p in swings if p.confirmed_idx is not None and p.confirmed_idx <= len(df) - 1]
    window_hit = len(confirmed) > MAX_SEARCH_SWINGS
    window = confirmed[-MAX_SEARCH_SWINGS:]
    found: dict[tuple[int, ...], WaveCount] = {}
    checked = 0
    rejected = 0
    skip_limit_hit = False
    primary_stats: dict = {}

    def consider(points: list[SwingPoint]) -> None:
        nonlocal checked, rejected
        checked += 1
        count = evaluate_impulse(
            points,
            window,
            df,
            symbol=symbol,
            timeframe=timeframe,
            degree=degree,
            fine_swings=fine_swings,
            atr=atr,
        )
        if report is not None:
            record_primary(primary_stats, "impulse", count, points=points, none_reason="направление или чередование точек не определено")
        if count is None or count.status == "invalid":
            rejected += 1
            return
        key = tuple(p.idx for p in points)
        found[key] = count

    def walk(start: int, chosen: list[SwingPoint]) -> None:
        nonlocal skip_limit_hit
        consider(chosen)
        if len(chosen) == 6:
            return
        direction = _direction(chosen)
        if direction is None:
            return
        need = _expected_kinds(direction, len(chosen) + 1)[-1]
        skipped = 0
        for j in range(start, len(window)):
            candidate = window[j]
            if candidate.kind != need:
                skipped += 1
                if skipped > MAX_SKIP_PIVOTS:
                    skip_limit_hit = True
                    break
                continue
            walk(j + 1, chosen + [candidate])
            skipped += 1
            if skipped > MAX_SKIP_PIVOTS:
                skip_limit_hit = True
                break

    for i, point in enumerate(window):
        walk(i + 1, [point])

    ranked = rank_counts(dedupe_counts(list(found.values())), last_price=_last_price(df, window))
    if report is not None:
        live = [item for item in ranked if item.status in {"complete", "developing"}]
        if live:
            outcome = "found"
        elif window_hit or skip_limit_hit:
            outcome = "not_found_within_search_limits"
        else:
            outcome = "no_valid_model"
        report.update(
            {
                "candidates_checked": checked,
                "candidates_rejected": rejected,
                "swing_window_hit": window_hit,
                "skip_limit_hit": skip_limit_hit,
                "outcome": outcome,
                "max_search_swings": MAX_SEARCH_SWINGS,
                "max_skip_pivots": MAX_SKIP_PIVOTS,
                "primary_impulse": primary_stats,
            }
        )
    return ranked


def hypothesis_identity(count: WaveCount) -> tuple:
    """Точный дубликат: то же направление, те же ортодоксальные индексы и цены, та же текущая волна."""
    points = tuple((int(p["idx"]), round(float(p["price"]), 6), p["kind"]) for p in count.points)
    return (count.direction, count.pattern, count.current_wave, points)


def dedupe_counts(counts: list[WaveCount]) -> list[WaveCount]:
    seen: set[tuple] = set()
    unique: list[WaveCount] = []
    for count in counts:
        key = hypothesis_identity(count)
        if key in seen:
            continue
        seen.add(key)
        unique.append(count)
    return unique


def rank_counts(counts: list[WaveCount], last_price: float | None, mode: str = "score") -> list[WaveCount]:
    def key(count: WaveCount) -> tuple:
        if mode == "rules":
            score_missing = 0
            score_value = 0.0
        elif mode == "score_coverage":
            product = None if count.score is None or count.score_coverage is None else count.score * count.score_coverage
            score_missing = 1 if product is None else 0
            score_value = 0.0 if product is None else -product
        else:
            score_missing = 1 if count.score is None else 0
            score_value = 0.0 if count.score is None else -count.score
        passed = -sum(1 for rule in count.rule_results if rule["result"] == "PASS")
        priority = PATTERN_PRIORITY.get(count.pattern, 99)
        if count.invalidation_price is None or last_price is None:
            distance = float("inf")
        else:
            distance = abs(last_price - count.invalidation_price)
        indexes = tuple(int(p["idx"]) for p in count.points)
        return (score_missing, score_value, passed, priority, distance, indexes)

    ordered = sorted(counts, key=key)
    # Полные и частичные счета конкурируют. Оставляем разные наборы точек.
    return ordered


def select_hypotheses(counts: list[WaveCount], limit: int = MAX_HYPOTHESES) -> list[WaveCount]:
    """Не больше трёх гипотез. Смена primary не делает прежний допустимый счёт invalid."""
    blocked = {"combination_candidate", "complex_zigzag"}
    live = dedupe_counts([
        c for c in counts
        if c.status in {"complete", "developing"} and not c.overlap_exception and c.pattern not in blocked
    ])
    chosen = live[:limit]
    for i, count in enumerate(chosen):
        count.role = "primary" if i == 0 else "alternate"
    return chosen


def _last_price(df: pd.DataFrame | None, swings: list[SwingPoint]) -> float | None:
    if df is not None and len(df):
        return float(df["close"].iloc[-1])
    if swings:
        return swings[-1].price
    return None
