"""Допуск Фибоначчи и ширина кластера. Попадание не подтверждает структуру."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, ulp


@dataclass(frozen=True)
class FibConfig:
    fib_tolerance: float = 0.05
    fib_min_wave_ticks: int = 10
    fib_atr_tolerance: float = 0.5
    cluster_width_atr: float = 1.0
    cluster_min_hits: int = 2


@dataclass(frozen=True)
class FibLevel:
    """Уровень и отдельная идентичность построения по его опорным точкам."""

    id: str
    measurement: str
    price: float


def construction_id(kind: str, *anchors: int) -> str:
    """Разные коэффициенты одних и тех же точек относятся к одному построению."""
    return f"{kind}:" + ":".join(str(index) for index in anchors)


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
    levels: list[FibLevel],
    width: float,
    min_hits: int = 2,
) -> list[dict[str, object]]:
    """Кластер — группа независимых измерений, вся ширина которой не больше порога."""
    if not isfinite(width) or width <= 0 or min_hits < 2:
        return []
    if any(not item.id or not item.measurement or not isfinite(item.price) for item in levels):
        raise ValueError("Уровни кластера должны иметь идентификаторы и конечную цену.")
    ordered = sorted(set(levels), key=lambda item: (item.price, item.measurement, item.id))
    found: list[frozenset[FibLevel]] = []
    for i, first in enumerate(ordered):
        group = [first]
        for item in ordered[i + 1 :]:
            if _within_width(first.price, item.price, width):
                group.append(item)
            else:
                break
        if len({item.measurement for item in group}) < min_hits:
            continue
        members = frozenset(group)
        if members not in found:
            found.append(members)
    maximal = [members for members in found if not any(members < other for other in found)]
    result = []
    for members in maximal:
        group = sorted(members, key=lambda item: (item.price, item.measurement, item.id))
        measurements = sorted({item.measurement for item in group})
        result.append({
            "low": group[0].price,
            "high": group[-1].price,
            "measurements": measurements,
            "hits": len(measurements),
            "levels": [{"id": item.id, "measurement": item.measurement, "price": item.price} for item in group],
        })
    return result


def _within_width(low: float, high: float, width: float) -> bool:
    span = high - low
    # Допуск округления не должен быть существенной долей ширины зоны,
    # даже если цены настолько велики, что шаг float больше самой зоны.
    rounding = min(2 * ulp(max(abs(low), abs(high))), width * 1e-12)
    return span <= width or span - width <= rounding


def cluster_span_ok(prices: list[float], width: float) -> bool:
    """Вся группа должна уместиться в ширину. Цепочка соседей шире порога кластером не является."""
    if len(prices) < 2 or not isfinite(width) or width <= 0 or not all(isfinite(price) for price in prices):
        return False
    return _within_width(min(prices), max(prices), width)
