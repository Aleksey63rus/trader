"""Сборка панели сценариев из текущих гипотез. Сделки не предлагаются."""
from __future__ import annotations

import json

from analysis.data_fingerprint import data_slice_id
from analysis.event_research import verified_research
from analysis.history import POINT_SYMBOLS, quality_report
from analysis.labels_ru import instrument_name
from analysis.harmony_te import opportunity_window
from analysis.models import WaveCount
from analysis.probability import boundary_of
from analysis.research_e import freeze_hypothesis
from analysis.scenario_timeline import LIVE_POLICY, choose_level, timeline


def price_decimals(frame) -> int:
    sample = [float(value) for value in frame["close"].tail(80).tolist()]
    digits = 0
    for value in sample:
        text = f"{value:.8f}".rstrip("0")
        if "." in text:
            digits = max(digits, len(text.split(".", 1)[1]))
    return min(max(digits, 2), 4)


def _direction(count: WaveCount) -> str:
    return "up" if str(count.direction).upper() == "UP" else "down"


def _event_tuple(scenario: dict) -> tuple:
    return (
        scenario.get("direction"),
        scenario.get("target"),
        scenario.get("cancel"),
        scenario.get("boundary"),
        scenario.get("horizon"),
        scenario.get("issued"),
    )


def _issued_scenarios(symbol: str, frame, snapshot: str) -> dict:
    """Возвращает выпуски только из исследования с подтверждённым срезом и журналом."""
    try:
        loaded = verified_research(symbol, frame)
        if loaded is None:
            return {}
        meta, rows = loaded
        if len(frame) > int(meta["bars"]) + 1:
            return {}
        usable = [row for row in rows if row.get("kind") != "unlabeled"]
        _, issues = timeline(frame, rows, policy=LIVE_POLICY)
        last_idx = min(len(frame), int(meta["bars"])) - 1
        current = {}
        for row in usable:
            if not row["formed_idx"] <= last_idx < row["formed_idx"] + row["observations"]:
                continue
            identity = json.dumps(row["identity"])
            if identity in current:
                return {}
            current[identity] = issues[row["episode_id"]]
        return current
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return {}


def build_scenario_panel(
    *,
    symbol: str,
    frame,
    counts: list[WaveCount],
    snapshot: str,
    weekly_bars: int,
) -> dict:
    code = symbol.upper()
    as_of = str(frame.index[-1])[:10]
    close = float(frame["close"].iloc[-1])
    quality = quality_report(frame, code)
    issued = _issued_scenarios(code, frame, snapshot)
    panel = {
        "symbol": code,
        "name": instrument_name(code),
        "asOf": as_of,
        "snapshot": snapshot,
        "daily_data_sha256": data_slice_id(frame),
        "demo": False,
        "unit": "POINT" if code in POINT_SYMBOLS else "RUB",
        "policy": LIVE_POLICY,
        "horizon": None,
        "close": close,
        "decimals": price_decimals(frame),
        "weekly_available": weekly_bars > 0,
        "bad_ohlc_bars": quality["bad_ohlc"],
        "scenarios": [],
        "window": opportunity_window(None),
    }
    if not counts or counts[0].status == "unlabeled":
        panel["window"] = opportunity_window(counts[0] if counts else None, frame=frame)
        return panel

    raw = []
    for index, count in enumerate(counts[:3]):
        frozen = freeze_hypothesis(
            count,
            formed_at=str(frame.index[-1]),
            formed_idx=len(frame) - 1,
            close=close,
        )
        issue = issued.get(json.dumps(frozen["identity"]))
        state, target = choose_level(frame, frozen)
        status = "diagnostic" if state == "active" else state
        elapsed = None
        issued_at = None
        initial_close = None
        ended = None
        if issue is not None:
            target = issue.target
            status = "active" if issue.outcome == "pending" else issue.outcome
            if status == "already_reached":
                status = "already_hit"
            issued_at = str(frame.index[issue.index].date())
            initial_close = float(frame["close"].iloc[issue.index])
            if status in {"active", "target_first", "invalidated", "ambiguous"}:
                last = issue.event_index
                elapsed = (last if last is not None else len(frame) - 1) - issue.index
                ended = str(frame.index[last].date()) if last is not None else None
        elif status == "already_reached":
            status = "already_hit"
        scenario = {
            "key": issue.key if issue else f"s{index}",
            "direction": _direction(count),
            "target": target,
            "cancel": (None if status == "completed_structure" else issue.invalidation if issue is not None else
                       None if count.invalidation_price is None or status == "complex_rules" else float(count.invalidation_price)),
            "boundary": issue.boundary if issue is not None else boundary_of(count.pattern, str(count.current_wave)),
            "status": status,
            "role": count.role,
            "pattern": count.pattern,
            "wave": count.current_wave,
            "wave_status": count.current_wave_status,
            "score": count.score,
            "coverage": count.score_coverage,
            "horizon": None,
            "issued": issued_at,
            "initialClose": initial_close,
            "elapsed": elapsed,
            "ended": ended,
            "estimate": None,
            "points": [
                [str(frame.index[int(point["idx"])])[:10], float(point["price"])]
                for point in count.points
                if 0 <= int(point["idx"]) < len(frame)
            ],
        }
        # Исторические частоты для 20-свечного эксперимента не оценивают событие без срока.
        raw.append(scenario)

    merged = []
    seen = {}
    for scenario in raw:
        marker = _event_tuple(scenario)
        if scenario["issued"] and marker in seen:
            seen[marker]["shared_markup"] = True
            continue
        if scenario["issued"]:
            seen[marker] = scenario
        merged.append(scenario)
    panel["scenarios"] = merged[:3]
    panel["window"] = opportunity_window(counts[0], frame=frame)
    _check_nested_targets(panel["scenarios"])
    return panel


def _check_nested_targets(scenarios: list[dict]) -> None:
    active = [item for item in scenarios if item.get("status") == "active" and item.get("estimate")]
    for left in active:
        for right in active:
            if left is right:
                continue
            if left["direction"] != right["direction"] or left["cancel"] != right["cancel"] or left["boundary"] != right["boundary"]:
                continue
            left_p = (left.get("estimate") or {}).get("p")
            right_p = (right.get("estimate") or {}).get("p")
            if left_p is None or right_p is None:
                continue
            farther = left if abs(left["target"] - left["cancel"]) > abs(right["target"] - right["cancel"]) else right
            nearer = right if farther is left else left
            if farther["estimate"]["p"] > nearer["estimate"]["p"]:
                farther["estimate"] = None
                nearer["estimate"] = None
