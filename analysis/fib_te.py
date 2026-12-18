"""Допуск Фибоначчи и ширина кластера. Попадание не подтверждает структуру."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FibConfig:
    fib_tolerance: float = 0.05
    fib_min_wave_ticks: int = 10
    fib_atr_tolerance: float = 0.5
    cluster_width_atr: float = 1.0
    cluster_min_hits: int = 2


def fib_tolerance(
    wave_length: float,
    atr: float | None,
    tick_size: float,
    cfg: FibConfig,
) -> float | None:
    """Относительный допуск, на короткой волне — доля ATR. Нижняя граница — шаг цены."""
    if wave_length <= 0 or tick_size <= 0:
        return None
    if wave_length < cfg.fib_min_wave_ticks * tick_size:
        if atr is None or atr <= 0:
            return None
        return max(cfg.fib_atr_tolerance * atr, tick_size)
    rel = cfg.fib_tolerance * wave_length
    if rel > wave_length:
        return None
    return max(rel, tick_size)


def unique_measurements(levels: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Одно измерение не считается дважды, даже если цена совпала."""
    seen: set[str] = set()
    unique: list[tuple[str, float]] = []
    for measurement_id, price in levels:
        if measurement_id in seen:
            continue
        seen.add(measurement_id)
        unique.append((measurement_id, price))
    return unique


def cluster_span_ok(prices: list[float], width: float) -> bool:
    """Вся группа должна уместиться в ширину. Цепочка соседей шире порога кластером не является."""
    if len(prices) < 2 or width <= 0:
        return False
    return max(prices) - min(prices) <= width
