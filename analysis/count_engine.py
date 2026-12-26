"""Сборка гипотез импульса: свинги, ранжирование, primary и alternate."""
from __future__ import annotations

from copy import deepcopy
import hashlib

import pandas as pd

import time

from analysis.corrections_te import search_corrections
from analysis.diagonal_te import search_diagonals
from analysis.harmony_te import harmony_note, hierarchy_note, prefer_harmony, impulse_harmony
from analysis.impulse_te import rank_counts, search_impulses, select_hypotheses
from analysis.indicators import calc_atr
from analysis.models import WaveCount
from analysis.swing_detector import find_swings
from analysis.search_trace import rank_id, rank_snapshot
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK, MAX_HYPOTHESES, RULES_VERSION, PATTERN_PRIORITY


def analyze(
    df: pd.DataFrame,
    *,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    lookback: int = LOOKBACK,
    htf_df: pd.DataFrame | None = None,
    nested: bool = False,
    rank_mode: str = "score",
    use_cache: bool = True,
) -> list[WaveCount]:
    """Один расчёт на закрытом ряде. Будущие бары в df передавать нельзя."""
    prepared = prepare_search(
        df,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        lookback=lookback,
        htf_df=htf_df,
        nested=nested,
        use_cache=use_cache,
    )
    if prepared is None:
        return [_unlabeled(symbol, timeframe, degree, "insufficient_bars")]
    return publish_from_search(prepared, rank_mode=rank_mode)


def prepare_search(
    df: pd.DataFrame,
    *,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    lookback: int = LOOKBACK,
    htf_df: pd.DataFrame | None = None,
    htf_timeframe: str = "W",
    htf_degree: str = "primary",
    htf_asof=None,
    nested: bool = False,
    use_cache: bool = True,
) -> dict | None:
    """Ищет кандидатов один раз. Ранжирование сюда не входит."""
    if df is None or len(df) == 0:
        return None
    asof = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else None
    if isinstance(df.index, pd.DatetimeIndex):
        frame = df.reset_index()
        frame = frame.rename(columns={frame.columns[0]: "datetime"})
    else:
        frame = df.reset_index(drop=True)
    atr_series = calc_atr(frame, ATR_PERIOD)
    atr = float(atr_series.iloc[-1]) if len(atr_series) and pd.notna(atr_series.iloc[-1]) else None
    coarse = find_swings(frame, lookback=lookback, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    fine = find_swings(frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    report: dict = {}
    started = time.perf_counter()
    found = search_impulses(
        coarse,
        frame,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        fine_swings=fine,
        atr=atr,
        report=report,
    )
    found.extend(search_corrections(
        coarse,
        frame,
        fine_swings=fine,
        atr=atr,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        check_children=False,
        report=report,
    ))
    found.extend(search_diagonals(
        coarse,
        frame,
        fine_swings=fine,
        atr=atr,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        report=report,
    ))
    htf_count = None
    parent_confirmed = None
    if htf_df is not None and not nested and asof is not None:
        from analysis.mtf import closed_htf_prefix

        prefix = closed_htf_prefix(htf_df, asof if htf_asof is None else htf_asof)
        if prefix is not None and len(prefix):
            htf_count = _htf_primary(
                prefix, symbol, timeframe=htf_timeframe, degree=htf_degree, use_cache=use_cache,
            )
            parent_confirmed = None if htf_count is None else bool(htf_count.structure_confirmed)
            report["htf_bars"] = len(prefix)
            report["htf_structure_confirmed"] = parent_confirmed
    report["search_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return {
        "found": found,
        "frame": frame,
        "fine": fine,
        "coarse": coarse,
        "atr": atr,
        "htf_count": htf_count,
        "report": report,
        "symbol": symbol,
        "timeframe": timeframe,
        "degree": degree,
        "started": started,
    }


def publish_from_search(prepared: dict, *, rank_mode: str = "score") -> list[WaveCount]:
    """Публикует гипотезы выбранным режимом ранжирования. Рабочий режим — score."""
    found = deepcopy(prepared["found"])
    frame = prepared["frame"]
    fine = prepared["fine"]
    atr = prepared["atr"]
    htf_count = prepared["htf_count"]
    report = dict(prepared["report"])
    last_price = float(frame["close"].iloc[-1])
    latest_swing = _latest_confirmed_swing(prepared.get("coarse") or [])
    completed_swings = _recent_completed_swings(prepared.get("coarse") or [])
    ranked = rank_counts(found, last_price=last_price, mode=rank_mode)
    rejected: list[WaveCount] = []
    chosen = publish_hypotheses(
        ranked, fine, frame, atr, last_price=last_price, report=report, rank_mode=rank_mode, rejected=rejected,
        latest_swing=latest_swing, completed_swings=completed_swings,
    )
    report["rejected_checked"] = [
        {"pattern": item.pattern, "direction": item.direction, "current_wave": item.current_wave,
         "points": deepcopy(item.points), "checklist_items": deepcopy(item.checklist_items),
         "rule_results": deepcopy(item.rule_results)}
        for item in rejected
    ]
    for count in chosen:
        _apply_context(count, frame, fine, htf_count)
    report["rank_final_factors"] = _rank_factors(chosen, last_price, latest_swing)
    final_steps = [rank_snapshot("после контекста", chosen)]
    chosen = rank_counts(chosen, last_price=last_price, mode=rank_mode)
    final_steps.append(rank_snapshot("сортировка по ключам", chosen))
    chosen = prefer_latest_swing(chosen, latest_swing)
    final_steps.append(rank_snapshot("последний экстремум", chosen))
    chosen = prefer_proven(chosen)
    final_steps.append(rank_snapshot("чек-лист", chosen))
    chosen = prefer_harmony(chosen)
    final_steps.append(rank_snapshot("гармония", chosen))
    chosen = _select_with_recent_completed(chosen, completed_swings, MAX_HYPOTHESES)
    final_steps.append(rank_snapshot("итог", chosen))
    report["rank_final_steps"] = final_steps
    report["elapsed_ms"] = round((time.perf_counter() - prepared["started"]) * 1000, 3)
    report["rank_mode"] = rank_mode
    LAST_BEST_CORRECTION.clear()
    shown = {id(item) for item in chosen}
    best_correction = next(
        (
            item for item in ranked
            if item.pattern not in {"impulse", "leading_diagonal", "ending_diagonal", "combination_candidate", "complex_zigzag"} and id(item) not in shown
        ),
        None,
    )
    if best_correction is not None:
        _refresh_structure(best_correction, fine, frame, atr)
        LAST_BEST_CORRECTION.update(best_correction.to_dict())
    LAST_SEARCH.clear()
    LAST_SEARCH.update(report)
    if not chosen:
        unlabeled = _unlabeled(prepared["symbol"], prepared["timeframe"], prepared["degree"], "ok")
        unlabeled.position_evidence.append(str(report.get("outcome", "no_valid_model")))
        shown = [unlabeled]
        failed = next((item for item in rejected if len(item.points) >= 2), None)
        if failed is not None:
            failed.role = "rejected"
            failed.status = "invalid"
            failed.checklist_verdict = "fail"
            shown.append(failed)
        return shown
    return chosen


LAST_SEARCH: dict = {}
LAST_BEST_CORRECTION: dict = {}
_HTF_CACHE: dict[tuple, WaveCount | None] = {}


def clear_htf_cache() -> None:
    _HTF_CACHE.clear()


def _htf_key(prefix: pd.DataFrame, symbol: str, timeframe: str = "W") -> tuple:
    digest = hashlib.sha256()
    digest.update(str(symbol).encode("utf-8"))
    digest.update(f"|{timeframe}|".encode("utf-8"))
    digest.update(RULES_VERSION.encode("utf-8"))
    digest.update(f"|{LOOKBACK}|{FINE_LOOKBACK}|{ATR_PERIOD}|{ATR_MULTIPLIER}|".encode("ascii"))
    columns = [name for name in ("open", "high", "low", "close", "volume") if name in prefix.columns]
    for stamp, row in prefix.iterrows():
        digest.update(str(stamp).encode("utf-8"))
        for name in columns:
            value = row[name]
            digest.update(b"|")
            digest.update(b"nan" if pd.isna(value) else float(value).hex().encode("ascii"))
    return (str(symbol), timeframe, digest.hexdigest(), RULES_VERSION)


def _htf_primary(
    prefix: pd.DataFrame,
    symbol: str,
    *,
    timeframe: str = "W",
    degree: str = "primary",
    use_cache: bool,
) -> WaveCount | None:
    key = _htf_key(prefix, symbol, timeframe)
    if use_cache and key in _HTF_CACHE:
        cached = _HTF_CACHE[key]
        return None if cached is None else deepcopy(cached)
    counts = analyze(prefix, symbol=symbol, timeframe=timeframe, degree=degree, nested=True, use_cache=use_cache)
    primary = next((item for item in counts if item.status != "unlabeled"), None)
    if use_cache:
        _HTF_CACHE[key] = None if primary is None else deepcopy(primary)
    return primary


# Сколько следующих гипотез можно добрать, если верхние получили структурный FAIL.
# Это предел перебора, не правило TE.
_INSPECT_CAP = 12


def publish_hypotheses(
    ranked: list[WaveCount],
    fine: list,
    frame: pd.DataFrame | None,
    atr: float | None,
    *,
    last_price: float | None,
    limit: int = MAX_HYPOTHESES,
    inspect_cap: int = _INSPECT_CAP,
    report: dict | None = None,
    rank_mode: str = "score",
    rejected: list[WaveCount] | None = None,
    latest_swing: dict | None = None,
    completed_swings: list[dict] | None = None,
) -> list[WaveCount]:
    """Идём по предварительному рейтингу. FAIL исключаем и берём следующую гипотезу."""
    from analysis.te_checklist import apply_checklist

    accepted: list[WaveCount] = []
    inspected = 0
    recent_inspected = 0
    completed_inspected = 0
    inspect_limit_hit = False
    blocked = {"combination_candidate", "complex_zigzag"}
    live = [
        count for count in ranked
        if count.pattern not in blocked and not count.overlap_exception and count.status in {"complete", "developing"}
    ]
    if report is not None:
        report["precheck_excluded"] = {
            "unsupported_pattern": sum(c.pattern in blocked for c in ranked),
            "overlap_exception": sum(c.pattern not in blocked and c.overlap_exception for c in ranked),
            "other_status": sum(c.pattern not in blocked and not c.overlap_exception and c.status not in {"complete", "developing"} for c in ranked),
        }
    seen: set[int] = set()
    preliminary_positions = {id(c): index + 1 for index, c in enumerate(ranked)} if report is not None else {}
    preliminary: dict = {}

    def consider(count: WaveCount, *, recent: bool = False, completed: bool = False) -> bool:
        nonlocal inspected, recent_inspected, completed_inspected
        before = _rank_factors([count], last_price, latest_swing) if report is not None else {}
        _refresh_structure(count, fine, frame, atr)
        apply_checklist(count)
        if report is not None:
            preliminary[rank_id(count)] = {"position": preliminary_positions[id(count)], "factors": next(iter(before.values()))}
        if completed:
            completed_inspected += 1
        elif recent:
            recent_inspected += 1
        else:
            inspected += 1
        seen.add(id(count))
        if count.status == "invalid" or count.checklist_verdict == "fail":
            if rejected is not None:
                rejected.append(count)
            return False
        accepted.append(count)
        return True

    for count in live:
        if inspected >= inspect_cap:
            inspect_limit_hit = True
            break
        consider(count)
        if len(accepted) >= limit:
            break
    if latest_swing is not None:
        # Отдельный добор вариантов у последнего подтверждённого экстремума.
        # Это предел перебора, не правило Эллиотта и не смена весов.
        for count in live:
            if recent_inspected >= inspect_cap:
                break
            if id(count) in seen or not _ends_at_swing(count, latest_swing):
                continue
            consider(count, recent=True)
    # Отдельная ограниченная очередь для завершённого импульса на одном из
    # двух последних подтверждённых экстремумов. Старые модели не добираются.
    completed_swings = completed_swings or []
    for swing in completed_swings:
        for count in live:
            if completed_inspected >= inspect_cap:
                break
            if (id(count) in seen or count.pattern != "impulse" or count.status != "complete"
                    or not _ends_at_swing(count, swing)):
                continue
            consider(count, completed=True)
        if completed_inspected >= inspect_cap:
            break
    if report is not None:
        recent_eligible = [count for count in live if latest_swing is not None and _ends_at_swing(count, latest_swing)]
        report["inspected"] = inspected
        report["inspect_cap"] = inspect_cap
        report["inspect_limit_hit"] = inspect_limit_hit
        report["recent_inspected"] = recent_inspected
        report["completed_inspected"] = completed_inspected
        report["completed_swings"] = completed_swings
        completed_eligible = [c for c in live if c.pattern == "impulse" and c.status == "complete"
                              and any(_ends_at_swing(c, s) for s in completed_swings)]
        report["completed_eligible_count"] = len(completed_eligible)
        report["completed_unchecked_count"] = sum(id(c) not in seen for c in completed_eligible)
        report["latest_swing"] = latest_swing
        report["eligible_count"] = len(live)
        report["unchecked_count"] = sum(id(count) not in seen for count in live)
        report["recent_eligible_count"] = len(recent_eligible)
        report["recent_unchecked_count"] = sum(id(count) not in seen for count in recent_eligible)
        report["rank_preliminary"] = preliminary
    if report is not None:
        # Снимок всех прошедших проверку до ограничения показа. Старший
        # контекст на этом шаге ещё не применён, роли экрана не присваиваются.
        report["accepted_before_context"] = [dict(c.to_dict(), role="unranked") for c in accepted]
        report["rank_candidates"] = {
            rank_id(c): {"pattern": c.pattern, "direction": c.direction,
                         "last": str(c.points[-1].get("timestamp", "")) if c.points else "",
                         "points": [p.get("idx") for p in c.points]}
            for c in accepted
        }
        report["rank_shortlist_factors"] = _rank_factors(accepted, last_price, latest_swing)
    steps = [rank_snapshot("допущенные", accepted)] if report is not None else []
    ordered = rank_counts(accepted, last_price=last_price, mode=rank_mode)
    if report is not None:
        steps.append(rank_snapshot("сортировка по ключам", ordered))
    ordered = prefer_latest_swing(ordered, latest_swing)
    if report is not None:
        steps.append(rank_snapshot("последний экстремум", ordered))
    ordered = prefer_proven(ordered)
    if report is not None:
        steps.append(rank_snapshot("чек-лист", ordered))
    ordered = prefer_harmony(ordered)
    if report is not None:
        steps.append(rank_snapshot("гармония", ordered))
    selected = _select_with_recent_completed(ordered, completed_swings, limit)
    if report is not None:
        steps.append(rank_snapshot("место для недавнего завершённого импульса", selected))
        steps.append(rank_snapshot("отобраны", selected))
        report["rank_shortlist_steps"] = steps
    return selected


def _rank_factors(counts: list[WaveCount], last_price: float | None, swing: dict | None) -> dict:
    factors = {}
    for count in counts:
        harmony = impulse_harmony(count)
        factors[rank_id(count)] = {
            "score": count.score,
            "coverage": count.score_coverage,
            "passed": sum(rule.get("result") == "PASS" for rule in count.rule_results),
            "priority": PATTERN_PRIORITY.get(count.pattern, 99),
            "distance": None if count.invalidation_price is None or last_price is None else abs(last_price - count.invalidation_price),
            "latest": None if swing is None else _ends_at_swing(count, swing),
            "proven": count.checklist_verdict == "pass",
            "harmony": None if harmony is None else harmony["score"],
        }
    return factors


def _confirm_selected(chosen: list[WaveCount], fine: list, frame: pd.DataFrame, atr: float | None) -> None:
    """Совместимый вызов: проверка уже отобранного списка без добора."""
    for count in chosen:
        _refresh_structure(count, fine, frame, atr)


def _refresh_structure(count: WaveCount, fine: list, frame: pd.DataFrame | None, atr: float | None) -> None:
    from analysis.corrections_te import (
        correction_slot,
        evaluate_double_zigzag,
        evaluate_flat,
        evaluate_regular_flat,
        evaluate_triangle,
        evaluate_zigzag,
    )
    from analysis.swing_detector import SwingPoint

    def as_point(raw: dict) -> SwingPoint:
        return SwingPoint(int(raw["idx"]), raw.get("timestamp"), float(raw["price"]), raw["kind"], raw.get("confirmed_idx"))

    if count.pattern == "impulse":
        by_rule = {item["rule"]: item for item in count.rule_results}
        pairs = (("w2_internal", 1, 2, False), ("w4_internal", 3, 4, True))
        for rule_name, left, right, allow_triangle in pairs:
            if rule_name not in by_rule or len(count.points) <= right:
                continue
            by_rule[rule_name]["result"] = correction_slot(
                as_point(count.points[left]),
                as_point(count.points[right]),
                fine,
                frame,
                allow_triangle=allow_triangle,
                atr=atr,
            )
        if any(item["result"] == "FAIL" for item in count.rule_results):
            count.status = "invalid"
            count.structure_confirmed = False
        else:
            count.structure_confirmed = all(
                item["result"] == "PASS" for item in count.rule_results if item["rule"] != "truncation_only_after_w5"
            )
        from analysis.te_checklist import apply_checklist

        apply_checklist(count)
        return

    points = [as_point(raw) for raw in count.points]
    common = {"fine_swings": fine, "atr": atr, "symbol": count.symbol, "timeframe": count.timeframe, "degree": count.degree}
    updated = None
    if count.pattern == "zigzag":
        updated = evaluate_zigzag(points, points, frame, check_children=True, **common)
    elif count.pattern in {"expanded_flat", "running_flat"}:
        updated = evaluate_flat(points, points, frame, check_children=True, **common)
    elif count.pattern == "regular_flat":
        updated = evaluate_regular_flat(points, points, frame, check_children=True, **common)
    elif count.pattern == "double_zigzag":
        updated = evaluate_double_zigzag(points, points, frame, check_children=True, **common)
    elif count.pattern == "triangle":
        updated = evaluate_triangle(
            points, points, frame, fine_swings=fine, atr=atr, check_children=True,
            symbol=count.symbol, timeframe=count.timeframe, degree=count.degree,
        )
    elif count.pattern in {"leading_diagonal", "ending_diagonal"}:
        from analysis.diagonal_te import evaluate_diagonal

        updated = evaluate_diagonal(
            points, points, frame, kind="leading" if count.pattern == "leading_diagonal" else "ending",
            fine_swings=fine, atr=atr, symbol=count.symbol, timeframe=count.timeframe, degree=count.degree,
        )
    if updated is None:
        count.status = "invalid"
        count.structure_confirmed = False
        return
    count.rule_results = updated.rule_results
    count.structure_confirmed = updated.structure_confirmed
    count.status = updated.status
    count.score = updated.score
    count.score_coverage = updated.score_coverage
    count.targets = updated.targets
    count.invalidation_price = updated.invalidation_price
    count.invalidation_rule = updated.invalidation_rule
    count.invalidation_reason = updated.invalidation_reason
    from analysis.te_checklist import apply_checklist

    apply_checklist(count)


def _apply_context(count: WaveCount, frame: pd.DataFrame, fine: list, htf: WaveCount | None) -> None:
    from analysis.models import guideline_score
    from analysis.mtf import htf_alignment
    from analysis.oscillators import oscillator_confirmation

    named = {item["name"]: item["result"] for item in count.guidelines_hit}

    def value_of(name: str, fallback: float | None | str) -> float | None | str:
        result = named.get(name)
        if result == "PASS":
            return 1.0
        if result == "FAIL":
            return 0.0
        if result == "NOT_APPLICABLE":
            return "NOT_APPLICABLE"
        return fallback

    alternation: float | None | str = "NOT_APPLICABLE" if count.pattern in {"leading_diagonal", "ending_diagonal"} else _alternation(count, fine)
    clusters = [item for item in count.targets if item.get("kind") == "cluster"]
    oscillator = oscillator_confirmation(frame, count.points, count.direction, count.pattern, clusters=clusters)
    htf_part: float | None | str = "NOT_APPLICABLE" if htf is None else htf_alignment(count, htf)
    parts = [
        (0.30, value_of("fib_cluster", None)),
        (0.20, alternation),
        (0.15, value_of("channel", None)),
        (0.15, oscillator),
        (0.10, value_of("volume", None)),
        (0.10, htf_part),
    ]
    score, coverage = guideline_score(parts)
    count.score = score
    count.score_coverage = coverage
    count.guidelines_hit = [
        {"name": "fib_cluster", "result": _label(parts[0][1])},
        {"name": "alternation", "result": _label(parts[1][1])},
        {"name": "channel", "result": _label(parts[2][1])},
        {"name": "oscillator", "result": _label(parts[3][1])},
        {"name": "volume", "result": _label(parts[4][1])},
        {"name": "htf_alignment", "result": _label(parts[5][1])},
    ]
    if count.pattern == "impulse":
        note = harmony_note(count)
        if note not in count.position_evidence:
            count.position_evidence.append(note)
        hierarchy = hierarchy_note(count, fine)
        if hierarchy not in count.position_evidence:
            count.position_evidence.append(hierarchy)


def _label(value: float | None | str) -> str:
    if value == "NOT_APPLICABLE":
        return "NOT_APPLICABLE"
    if value is None:
        return "UNKNOWN"
    return "PASS" if float(value) >= 1 else "FAIL"


def _alternation(count: WaveCount, fine: list) -> float | None:
    if count.pattern != "impulse" or len(count.points) < 5:
        return None
    left = _family(count.points[1], count.points[2], fine)
    right = _family(count.points[3], count.points[4], fine)
    if left is None or right is None:
        return None
    return 1.0 if left != right else 0.0


def _family(start: dict, end: dict, fine: list) -> str | None:
    from analysis.corrections_te import evaluate_flat, evaluate_regular_flat, evaluate_triangle, evaluate_zigzag

    inside = [point for point in fine if start["idx"] <= point.idx <= end["idx"]]
    if len(inside) < 4:
        return None
    zigzag = evaluate_zigzag(inside[:4], inside[:4], None, check_children=False)
    if zigzag is not None and zigzag.status == "complete":
        return "sharp"
    flat = evaluate_flat(inside[:4], inside[:4], None, check_children=False)
    if flat is not None and flat.status == "complete":
        return "sideways"
    regular = evaluate_regular_flat(inside[:4], inside[:4], None, check_children=False)
    if regular is not None and regular.status == "complete":
        return "sideways"
    if len(inside) >= 6:
        triangle = evaluate_triangle(inside[:6], atr=1.0, check_children=False)
        if triangle is not None and triangle.status == "complete":
            return "sideways"
    return None


def _latest_confirmed_swing(coarse: list) -> dict | None:
    """Последний подтверждённый экстремум. Если на одной свече оба края, порядок неизвестен."""
    if not coarse:
        return None
    latest = coarse[-1]
    if latest.confirmed_idx is None:
        return None
    if len(coarse) > 1 and coarse[-2].idx == latest.idx and coarse[-2].kind != latest.kind:
        return None
    return {
        "idx": int(latest.idx),
        "confirmed_idx": int(latest.confirmed_idx),
        "kind": latest.kind,
        "price": float(latest.price),
    }


def _ends_at_swing(count: WaveCount, swing: dict) -> bool:
    if not count.points:
        return False
    end = count.points[-1]
    return (
        end.get("idx") == swing["idx"]
        and end.get("confirmed_idx") == swing["confirmed_idx"]
        and end.get("kind") == swing["kind"]
        and end.get("price") == swing["price"]
    )


def _recent_completed_swings(coarse: list) -> list[dict]:
    """Два последних экстремума, только если их порядок однозначен."""
    if not coarse or _latest_confirmed_swing(coarse) is None:
        return []
    result = []
    for index in range(len(coarse) - 1, max(-1, len(coarse) - 3), -1):
        point = coarse[index]
        if point.confirmed_idx is None:
            return []
        # Не назначаем последовательность, если в той же свече есть другой край.
        if any(other.idx == point.idx and other.kind != point.kind for other in coarse):
            return []
        result.append({"idx": int(point.idx), "confirmed_idx": int(point.confirmed_idx),
                       "kind": point.kind, "price": float(point.price)})
    return result


def _select_with_recent_completed(counts: list[WaveCount], swings: list[dict], limit: int) -> list[WaveCount]:
    """Оставляет одно место для проверенного завершённого импульса у недавнего экстремума."""
    selected = select_hypotheses(counts, limit)
    if not swings or limit < 2 or not selected:
        return selected
    def eligible(count: WaveCount, swing: dict) -> bool:
        return (count.status == "complete" and count.pattern == "impulse"
                and count.checklist_verdict != "fail" and not count.overlap_exception
                and _ends_at_swing(count, swing))
    if any(eligible(count, swing) for count in selected for swing in swings):
        return selected
    candidate = next((count for swing in swings for count in counts if eligible(count, swing)), None)
    if candidate is None:
        return selected
    if len(selected) == limit:
        selected[-1] = candidate
    else:
        selected.append(candidate)
    for index, count in enumerate(selected):
        count.role = "primary" if index == 0 else "alternate"
    return selected


def prefer_latest_swing(counts: list[WaveCount], swing: dict | None) -> list[WaveCount]:
    """Среди уже допущенных вариантов выше ставит те, что заканчиваются на последнем экстремуме."""
    if swing is None:
        return counts
    current = [count for count in counts if _ends_at_swing(count, swing)]
    older = [count for count in counts if not _ends_at_swing(count, swing)]
    return current + older


def prefer_proven(counts: list[WaveCount]) -> list[WaveCount]:
    """Доказанный чек-лист выше недоказанного. Более поздняя точка этого не отменяет."""
    proven = [count for count in counts if count.checklist_verdict == "pass"]
    rest = [count for count in counts if count.checklist_verdict != "pass"]
    return proven + rest


def _unlabeled(symbol: str, timeframe: str, degree: str, quality: str) -> WaveCount:
    return WaveCount(
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        pattern="impulse",
        status="unlabeled",
        direction="UP",
        role="primary",
        data_quality=quality,
        rules_version=RULES_VERSION,
        current_wave="unknown",
        current_wave_status="developing",
        position_evidence=["нет допустимого счёта TE"],
    )
