"""Учебное построение уровней по вручную выбранным точкам."""
from __future__ import annotations

import math
from decimal import Decimal

from analysis.fib_te import extension_price, retracement_price


FIB_MODES = {
    "correction_grid": ("Сетка коррекции", (0.236, 0.382, 0.5, 0.618, 0.786)),
    "impulse_grid": ("Сетка импульса", (1.272, 1.618, 2.0, 2.618)),
    "correction_extension": ("Расширение коррекции", (0.618, 0.786, 1.0, 1.272, 1.618)),
    "impulse_extension": ("Расширение импульса", (0.618, 0.786, 1.0, 1.272, 1.618, 2.0, 2.618)),
}


def calculate_levels(mode: str, start: float, end: float, origin: float | None = None) -> dict:
    """Сетка идёт от конца к началу; расширение откладывается от третьей точки."""
    spec = FIB_MODES.get(mode)
    if spec is None:
        raise ValueError("Неизвестный тип измерения.")
    extension = mode.endswith("extension")
    values = [start, end] + ([origin] if extension else [])
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Введите конечные положительные цены всех необходимых точек.")
    if start == end:
        raise ValueError("Начало и конец исходного движения должны различаться.")
    levels = []
    for ratio in spec[1]:
        price = extension_price(origin, start, end, ratio) if extension else retracement_price(start, end, ratio)
        if not math.isfinite(price):
            raise ValueError("При выбранных ценах уровень выходит за допустимые числовые пределы.")
        levels.append({"ratio": ratio, "price": price})
    return {"mode": spec[0], "levels": levels}


def check_clusters(levels: list[dict], width: float) -> list[dict]:
    """Группы разных построений в заданной ширине; названия задаёт человек.

    Несколько уровней одного построения допустимы внутри группы, но считаются
    одним построением. Эта функция не участвует в рабочем ранжировании.
    """
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) or width <= 0:
        raise ValueError("Ширина зоны должна быть конечным положительным числом.")
    if len(levels) < 2 or len(levels) > 100:
        raise ValueError("Введите от 2 до 100 уровней.")
    cleaned: set[tuple[str, float]] = set()
    for level in levels:
        name, price = level.get("measurement"), level.get("price")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 64:
            raise ValueError("Укажите название каждого построения длиной не более 64 знаков.")
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            raise ValueError("Цены уровней должны быть конечными положительными числами.")
        cleaned.add((name.strip(), float(price)))

    ordered = sorted(cleaned, key=lambda item: (item[1], item[0]))
    candidates = []
    decimal_width = Decimal(str(width))
    for index, (_, left) in enumerate(ordered):
        left_decimal = Decimal(str(left))
        group = [item for item in ordered[index:] if Decimal(str(item[1])) - left_decimal <= decimal_width]
        names = sorted({item[0] for item in group})
        if len(names) < 2:
            continue
        candidates.append((frozenset(group), names))
    maximal = [
        (members, names) for members, names in candidates
        if not any(members < other for other, _ in candidates)
    ]
    return [
        {
            "low": min(price for _, price in members),
            "high": max(price for _, price in members),
            "measurements": names,
            "hits": len(names),
            "levels": [{"measurement": name, "price": price} for name, price in sorted(members, key=lambda item: (item[1], item[0]))],
        }
        for members, names in maximal
    ]
