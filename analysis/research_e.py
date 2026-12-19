"""Аналитический бэктест гипотез. Сделки, прибыль и брокер сюда не входят."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import pandas as pd

from analysis.count_engine import prepare_search, publish_from_search
from analysis.forecast_eval import (
    evaluate_forecast,
    nearest_level,
    usable_clusters,
    usable_levels,
)
from analysis.history import HORIZON_BARS, WARMUP_BARS, quality_report, snapshot_id
from analysis.indicators import calc_atr
from analysis.models import WaveCount
from analysis.mtf import weekly_from_daily
from config import ATR_PERIOD, RULES_VERSION

EXPERIMENTS = {
    "E1": {"rank_mode": None, "mtf": False},
    "E2": {"rank_mode": "rules", "mtf": False},
    "E3": {"rank_mode": "score", "mtf": False},
    "E4": {"rank_mode": "score_coverage", "mtf": False},
    "E5": {"rank_mode": "score", "mtf": True},
    "E6": {"rank_mode": "score_coverage", "mtf": True},
}


def forecast_identity(count: WaveCount) -> tuple:
    points = tuple(
        (str(point.get("timestamp")), round(float(point["price"]), 4), point.get("kind"))
        for point in count.points
    )
    targets = tuple(
        (
            item.get("kind"),
            item.get("id"),
            None if item.get("price") is None else round(float(item["price"]), 4),
            None if item.get("low") is None else round(float(item["low"]), 4),
            None if item.get("high") is None else round(float(item["high"]), 4),
        )
        for item in count.targets
    )
    invalidation = None if count.invalidation_price is None else round(float(count.invalidation_price), 4)
    return (
        count.symbol,
        count.timeframe,
        count.pattern,
        count.direction,
        count.current_wave,
        count.current_wave_status,
        count.status,
        points,
        invalidation,
        targets,
    )


def episode_id(identity: tuple, formed_at: str) -> str:
    raw = json.dumps({"identity": identity, "formed_at": formed_at}, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def freeze_hypothesis(count: WaveCount, *, formed_at: str, formed_idx: int, close: float) -> dict[str, Any]:
    identity = forecast_identity(count)
    levels = usable_levels(count.targets, count.direction, close)
    clusters = usable_clusters(count.targets, count.direction, close)
    primary_target = nearest_level(levels, close)
    kind = "developing_forecast"
    if count.status == "unlabeled":
        kind = "unlabeled"
    elif count.current_wave_status == "complete" or count.status == "complete":
        kind = "completed_structure"
    elif primary_target is None:
        kind = "no_target"
    return {
        "episode_id": episode_id(identity, formed_at),
        "identity": identity,
        "formed_at": formed_at,
        "formed_idx": formed_idx,
        "close": close,
        "kind": kind,
        "symbol": count.symbol,
        "timeframe": count.timeframe,
        "pattern": count.pattern,
        "direction": count.direction,
        "current_wave": count.current_wave,
        "current_wave_status": count.current_wave_status,
        "status": count.status,
        "role": count.role,
        "points": deepcopy(count.points),
        "rule_results": deepcopy(count.rule_results),
        "structure_confirmed": count.structure_confirmed,
        "score": count.score,
        "score_coverage": count.score_coverage,
        "guidelines_hit": deepcopy(count.guidelines_hit),
        "targets": deepcopy(count.targets),
        "primary_target": deepcopy(primary_target),
        "clusters": deepcopy(clusters),
        "invalidation_price": count.invalidation_price,
        "invalidation_rule": count.invalidation_rule,
        "horizon_bars": HORIZON_BARS,
        "rules_version": count.rules_version or RULES_VERSION,
        "observations": 1,
        "last_seen": formed_at,
    }


def observe(episodes: list[dict[str, Any]], frozen: dict[str, Any]) -> None:
    if episodes and episodes[-1]["identity"] == frozen["identity"] and episodes[-1]["kind"] == frozen["kind"]:
        episodes[-1]["observations"] += 1
        episodes[-1]["last_seen"] = frozen["formed_at"]
        return
    episodes.append(frozen)


def advance_active(
    episodes: list[dict[str, Any]],
    active: dict[tuple, dict[str, Any]],
    frozen_rows: list[dict[str, Any]],
) -> dict[tuple, dict[str, Any]]:
    """Продолжает эпизод, пока та же гипотеза видна на следующем баре без разрыва."""
    nxt: dict[tuple, dict[str, Any]] = {}
    for frozen in frozen_rows:
        ident = frozen["identity"]
        current = active.get(ident)
        if current is not None and current["kind"] == frozen["kind"]:
            current["observations"] += 1
            current["last_seen"] = frozen["formed_at"]
            nxt[ident] = current
            continue
        episodes.append(frozen)
        nxt[ident] = frozen
    return nxt


def evaluate_episode(frame: pd.DataFrame, episode: dict[str, Any]) -> dict[str, Any]:
    result = dict(episode)
    if episode["kind"] == "unlabeled":
        result["outcome"] = "unlabeled"
        result["bars_to_event"] = None
        return result
    if episode["kind"] == "completed_structure":
        result["outcome"] = "completed_structure"
        result["bars_to_event"] = None
        return result
    points = episode.get("points") or []
    start_idx = min((int(point["idx"]) for point in points), default=int(episode["formed_idx"]))
    judged = evaluate_forecast(
        frame,
        int(episode["formed_idx"]),
        direction=episode["direction"],
        target=episode.get("primary_target"),
        invalidation=episode.get("invalidation_price"),
        current_wave=str(episode.get("current_wave") or ""),
        pattern=str(episode.get("pattern") or ""),
        start_idx=start_idx,
    )
    result.update(judged)
    cluster_outcomes = []
    for cluster in episode.get("clusters") or []:
        cluster_outcomes.append(
            evaluate_forecast(
                frame,
                int(episode["formed_idx"]),
                direction=episode["direction"],
                target=cluster,
                invalidation=episode.get("invalidation_price"),
                current_wave=str(episode.get("current_wave") or ""),
                pattern=str(episode.get("pattern") or ""),
                start_idx=start_idx,
            )
        )
    result["cluster_outcomes"] = cluster_outcomes
    return result


def _rate(count: int, denominator: int) -> dict[str, Any]:
    return {
        "count": count,
        "denominator": denominator,
        "rate": None if denominator == 0 else count / denominator,
    }


def summarize(episodes: list[dict[str, Any]], observations: int, unlabeled_observations: int) -> dict[str, Any]:
    resolved_names = {"target_first", "invalidated", "ambiguous", "expired"}
    developing = [item for item in episodes if item["kind"] in {"developing_forecast", "no_target"}]
    scored = [item for item in developing if item.get("outcome") in resolved_names or item.get("outcome") == "pending"]
    resolved = [item for item in scored if item.get("outcome") in resolved_names]
    target_bars = [item["bars_to_event"] for item in episodes if item.get("outcome") == "target_first" and item.get("bars_to_event") is not None]
    stop_bars = [item["bars_to_event"] for item in episodes if item.get("outcome") == "invalidated" and item.get("bars_to_event") is not None]
    scores = [item["score"] for item in developing if item.get("score") is not None]
    coverages = [item["score_coverage"] for item in developing if item.get("score_coverage") is not None]

    def group(field: str) -> dict[str, Any]:
        buckets: dict[str, list] = {}
        for item in developing:
            buckets.setdefault(str(item.get(field)), []).append(item)
        out = {}
        for name, rows in buckets.items():
            done = [row for row in rows if row.get("outcome") in resolved_names]
            wins = sum(1 for row in done if row.get("outcome") == "target_first")
            out[name] = {"episodes": len(rows), "resolved": len(done), "target_first": _rate(wins, len(done))}
        return out

    primary = [item for item in developing if item.get("role") == "primary"]
    alternate = [item for item in developing if item.get("role") == "alternate"]
    return {
        "observations": observations,
        "episodes": len(episodes),
        "unlabeled_observations": unlabeled_observations,
        "unlabeled_rate": _rate(unlabeled_observations, observations),
        "unlabeled_episodes": sum(1 for item in episodes if item["kind"] == "unlabeled"),
        "no_target_episodes": sum(1 for item in episodes if item["kind"] == "no_target"),
        "completed_structure_episodes": sum(1 for item in episodes if item["kind"] == "completed_structure"),
        "already_reached": sum(1 for item in episodes if item.get("outcome") == "already_reached"),
        "target_first": _rate(sum(1 for item in resolved if item.get("outcome") == "target_first"), len(resolved)),
        "invalidated": _rate(sum(1 for item in resolved if item.get("outcome") == "invalidated"), len(resolved)),
        "ambiguous": _rate(sum(1 for item in resolved if item.get("outcome") == "ambiguous"), len(resolved)),
        "expired": _rate(sum(1 for item in resolved if item.get("outcome") == "expired"), len(resolved)),
        "pending": _rate(sum(1 for item in scored if item.get("outcome") == "pending"), len(scored)),
        "median_bars_to_target": None if not target_bars else float(pd.Series(target_bars).median()),
        "median_bars_to_invalidation": None if not stop_bars else float(pd.Series(stop_bars).median()),
        "primary": {
            "episodes": len(primary),
            "target_first": _rate(
                sum(1 for item in primary if item.get("outcome") == "target_first"),
                sum(1 for item in primary if item.get("outcome") in resolved_names),
            ),
        },
        "alternate": {
            "episodes": len(alternate),
            "target_first": _rate(
                sum(1 for item in alternate if item.get("outcome") == "target_first"),
                sum(1 for item in alternate if item.get("outcome") in resolved_names),
            ),
        },
        "score_median": None if not scores else float(pd.Series(scores).median()),
        "coverage_median": None if not coverages else float(pd.Series(coverages).median()),
        "by_pattern": group("pattern"),
        "by_wave": group("current_wave"),
        "by_direction": group("direction"),
    }


def median_distances(episodes: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    targets = []
    stops = []
    for item in episodes:
        if item.get("role") != "primary" or item.get("kind") != "developing_forecast":
            continue
        target = item.get("primary_target") or {}
        if target.get("price") is None or item.get("invalidation_price") is None:
            continue
        targets.append(abs(float(target["price"]) - float(item["close"])))
        stops.append(abs(float(item["close"]) - float(item["invalidation_price"])))
    if not targets or not stops:
        return None, None
    return float(pd.Series(targets).median()), float(pd.Series(stops).median())


def build_e1(frame: pd.DataFrame, target_distance: float | None, stop_distance: float | None) -> list[dict[str, Any]]:
    atr = calc_atr(frame.reset_index(drop=True), ATR_PERIOD)
    episodes: list[dict[str, Any]] = []
    current_direction = None
    for idx in range(max(WARMUP_BARS, 20), len(frame)):
        close = float(frame["close"].iloc[idx])
        prev = float(frame["close"].iloc[idx - 20])
        if close > prev:
            direction = "UP"
        elif close < prev:
            direction = "DOWN"
        else:
            direction = None
        formed_at = str(frame.index[idx])
        if direction is None:
            frozen = {
                "identity": ("E1", "flat", formed_at),
                "kind": "unlabeled",
                "formed_at": formed_at,
                "formed_idx": idx,
                "role": "primary",
                "observations": 1,
                "last_seen": formed_at,
                "pattern": "trend",
                "direction": "FLAT",
                "current_wave": "none",
            }
            observe(episodes, frozen)
            current_direction = None
            continue
        if direction == current_direction and episodes and episodes[-1]["kind"] == "developing_forecast":
            episodes[-1]["observations"] += 1
            episodes[-1]["last_seen"] = formed_at
            continue
        atr_now = float(atr.iloc[idx]) if pd.notna(atr.iloc[idx]) else None
        goal = target_distance if target_distance is not None else (None if atr_now is None else 2.0 * atr_now)
        stop = stop_distance if stop_distance is not None else (None if atr_now is None else 1.0 * atr_now)
        if goal is None or stop is None:
            continue
        target_price = close + goal if direction == "UP" else close - goal
        invalidation = close - stop if direction == "UP" else close + stop
        frozen = {
            "identity": ("E1", direction, formed_at, round(target_price, 4), round(invalidation, 4)),
            "episode_id": episode_id(("E1", direction, formed_at), formed_at),
            "kind": "developing_forecast",
            "formed_at": formed_at,
            "formed_idx": idx,
            "close": close,
            "symbol": "",
            "timeframe": "D",
            "pattern": "trend",
            "direction": direction,
            "current_wave": "trend",
            "current_wave_status": "developing",
            "status": "developing",
            "role": "primary",
            "primary_target": {"kind": "level", "id": "e1_target", "price": target_price},
            "clusters": [],
            "invalidation_price": invalidation,
            "horizon_bars": HORIZON_BARS,
            "rules_version": RULES_VERSION,
            "score": None,
            "score_coverage": None,
            "observations": 1,
            "last_seen": formed_at,
            "structure_confirmed": False,
        }
        observe(episodes, frozen)
        current_direction = direction
    return episodes


def analyze_prefix(frame: pd.DataFrame, idx: int, symbol: str, *, mtf: bool, use_cache: bool = True) -> dict:
    prefix = frame.iloc[: idx + 1]
    weekly = weekly_from_daily(prefix) if mtf else None
    prepared = prepare_search(prefix, symbol=symbol, timeframe="D", htf_df=weekly, use_cache=use_cache)
    return prepared


def hypotheses_for_mode(prepared: dict, rank_mode: str) -> list[WaveCount]:
    return publish_from_search(prepared, rank_mode=rank_mode)


def walk_symbol(
    frame: pd.DataFrame,
    symbol: str,
    *,
    snapshot: str,
    settings: dict[str, Any],
    use_cache: bool = True,
    start: int = WARMUP_BARS,
    end: int | None = None,
) -> dict[str, Any]:
    last = len(frame) - 1 if end is None else end
    observations = {name: [] for name in ("E2", "E3", "E4", "E5", "E6")}
    active = {name: {} for name in observations}
    for idx in range(start, last + 1):
        formed_at = str(frame.index[idx])
        close = float(frame["close"].iloc[idx])
        plain = analyze_prefix(frame, idx, symbol, mtf=False, use_cache=use_cache)
        multi = analyze_prefix(frame, idx, symbol, mtf=True, use_cache=use_cache)
        mapping = {"E2": (plain, "rules"), "E3": (plain, "score"), "E4": (plain, "score_coverage"), "E5": (multi, "score"), "E6": (multi, "score_coverage")}
        for name, (prepared, mode) in mapping.items():
            counts = hypotheses_for_mode(prepared, mode)
            frozen_rows = []
            if not counts or counts[0].status == "unlabeled":
                frozen_rows.append(
                    {
                        "identity": (symbol, name, "unlabeled"),
                        "kind": "unlabeled",
                        "formed_at": formed_at,
                        "formed_idx": idx,
                        "role": "primary",
                        "observations": 1,
                        "last_seen": formed_at,
                        "pattern": "unlabeled",
                        "direction": "UP",
                        "current_wave": "unknown",
                        "episode_id": episode_id((symbol, name, "unlabeled"), formed_at),
                    }
                )
            else:
                for count in counts:
                    frozen = freeze_hypothesis(count, formed_at=formed_at, formed_idx=idx, close=close)
                    frozen["experiment"] = name
                    frozen["data_snapshot_id"] = snapshot
                    frozen["settings"] = settings
                    frozen["htf_structure_confirmed"] = prepared["report"].get("htf_structure_confirmed")
                    frozen_rows.append(frozen)
            active[name] = advance_active(observations[name], active[name], frozen_rows)
    evaluated = {}
    for name, rows in observations.items():
        evaluated[name] = [evaluate_episode(frame, item) for item in rows]
    target_distance, stop_distance = median_distances(evaluated["E3"])
    e1 = [evaluate_episode(frame, item) for item in build_e1(frame, target_distance, stop_distance)]
    evaluated["E1"] = e1
    observation_count = last - start + 1
    summary = {
        name: summarize(
            rows,
            observation_count,
            sum(item["observations"] for item in rows if item["kind"] == "unlabeled"),
        )
        for name, rows in evaluated.items()
    }
    return {
        "symbol": symbol,
        "snapshot": snapshot,
        "quality": quality_report(frame, symbol),
        "e1_distances": {"target": target_distance, "stop": stop_distance},
        "episodes": evaluated,
        "summary": summary,
        "settings": settings,
    }
