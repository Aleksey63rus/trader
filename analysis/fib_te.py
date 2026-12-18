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


def retracement_price(start: float, end: float, ratio: float) -> float:
    """Уровень отката от ортодоксального конца импульса к его началу."""
    return end - ratio * (end - start)


def extension_price(origin: float, impulse_start: float, impulse_end: float, ratio: float) -> float:
    """Расширение от точки origin на долю хода impulse_start → impulse_end."""
    return origin + ratio * (impulse_end - impulse_start)


def build_clusters(
    levels: list[tuple[str, float]],
    width: float,
    min_hits: int = 2,
) -> list[dict[str, object]]:
    """Кластер — группа независимых измерений, вся ширина которой не больше порога."""
    unique = sorted(unique_measurements(levels), key=lambda item: item[1])
    found: list[dict[str, object]] = []
    seen: set[tuple[str, ...]] = set()
    for i, (_, left) in enumerate(unique):
        group = [unique[i]]
        for item in unique[i + 1 :]:
            if item[1] - left <= width:
                group.append(item)
            else:
                break
        ids = tuple(sorted(item[0] for item in group))
        prices = [item[1] for item in group]
        if len(ids) < min_hits or ids in seen or not cluster_span_ok(prices, width):
            continue
        seen.add(ids)
        found.append(
            {
                "low": min(prices),
                "high": max(prices),
                "measurements": list(ids),
                "hits": len(ids),
            }
        )
    maximal = []
    for cluster in found:
        members = set(cluster["measurements"])  # type: ignore[arg-type]
        if any(members < set(other["measurements"]) for other in found):  # type: ignore[arg-type]
            continue
        maximal.append(cluster)
    return maximal


def cluster_span_ok(prices: list[float], width: float) -> bool:
    """Вся группа должна уместиться в ширину. Цепочка соседей шире порога кластером не является."""
    if len(prices) < 2 or width <= 0:
        return False
    return max(prices) - min(prices) <= width
