"""Оценка уже зафиксированного прогноза. Будущие бары сюда передаёт только этот модуль."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis.history import HORIZON_BARS

_TOUCH_WAVES = {"4"}
_TOUCH_PATTERNS = {"impulse", "leading_diagonal", "ending_diagonal"}


def usable_levels(targets: list[dict[str, Any]], direction: str, close: float) -> list[dict[str, Any]]:
    found = []
    for target in targets:
        if target.get("kind") != "level" or target.get("price") is None:
            continue
        price = float(target["price"])
        if direction == "UP" and price > close:
            found.append(target)
        elif direction == "DOWN" and price < close:
            found.append(target)
    return found


def usable_clusters(targets: list[dict[str, Any]], direction: str, close: float) -> list[dict[str, Any]]:
    found = []
    for target in targets:
        if target.get("kind") != "cluster":
            continue
        low = float(target["low"])
        high = float(target["high"])
        if direction == "UP" and low > close:
            found.append(target)
        elif direction == "DOWN" and high < close:
            found.append(target)
    return found


def nearest_level(levels: list[dict[str, Any]], close: float) -> dict[str, Any] | None:
    if not levels:
        return None
    return min(levels, key=lambda item: abs(float(item["price"]) - close))


def target_touched(bar: pd.Series, direction: str, target: dict[str, Any]) -> bool:
    if target.get("kind") == "cluster":
        return float(bar["low"]) <= float(target["high"]) and float(bar["high"]) >= float(target["low"])
    price = float(target["price"])
    if direction == "UP":
        return float(bar["high"]) >= price
    return float(bar["low"]) <= price


def invalidation_touched(
    bar: pd.Series,
    *,
    direction: str,
    invalidation: float,
    current_wave: str,
    pattern: str,
    close: float,
) -> bool:
    touch = current_wave in _TOUCH_WAVES and pattern in _TOUCH_PATTERNS
    below = invalidation < close
    if below:
        return float(bar["low"]) <= invalidation if touch else float(bar["low"]) < invalidation
    return float(bar["high"]) >= invalidation if touch else float(bar["high"]) > invalidation


def already_reached(
    frame: pd.DataFrame,
    formed_idx: int,
    direction: str,
    target: dict[str, Any],
    start_idx: int = 0,
) -> bool:
    """Цель уже была внутри текущей структуры. Более ранняя история ряда сюда не входит."""
    left = max(0, int(start_idx))
    window = frame.iloc[left : formed_idx + 1]
    return any(target_touched(window.iloc[i], direction, target) for i in range(len(window)))


def evaluate_forecast(
    frame: pd.DataFrame,
    formed_idx: int,
    *,
    direction: str,
    target: dict[str, Any] | None,
    invalidation: float | None,
    current_wave: str,
    pattern: str,
    horizon: int = HORIZON_BARS,
    start_idx: int = 0,
) -> dict[str, Any]:
    """Исход после бара formed_idx. Сам бар формирования в будущую проверку не входит."""
    close = float(frame["close"].iloc[formed_idx])
    if target is None:
        return {"outcome": "no_target", "bars_to_event": None, "event_idx": None}
    if already_reached(frame, formed_idx, direction, target, start_idx=start_idx):
        return {"outcome": "already_reached", "bars_to_event": None, "event_idx": None}
    last = min(len(frame) - 1, formed_idx + horizon)
    for idx in range(formed_idx + 1, last + 1):
        bar = frame.iloc[idx]
        hit_target = target_touched(bar, direction, target)
        hit_stop = False
        if invalidation is not None:
            hit_stop = invalidation_touched(
                bar,
                direction=direction,
                invalidation=float(invalidation),
                current_wave=current_wave,
                pattern=pattern,
                close=close,
            )
        if hit_target and hit_stop:
            return {"outcome": "ambiguous", "bars_to_event": idx - formed_idx, "event_idx": idx}
        if hit_target:
            return {"outcome": "target_first", "bars_to_event": idx - formed_idx, "event_idx": idx}
        if hit_stop:
            return {"outcome": "invalidated", "bars_to_event": idx - formed_idx, "event_idx": idx}
    if last < formed_idx + horizon:
        return {"outcome": "pending", "bars_to_event": None, "event_idx": None}
    return {"outcome": "expired", "bars_to_event": None, "event_idx": None}
