"""Разбор комбинаций W-X-Y и W-X-Y-X-Z по правилам каталога TE.

Два зигзага подряд остаются двойным зигзагом. Комбинация не становится
основным счётом и не выпускает сценарий.
"""
from __future__ import annotations

from analysis.corrections_te import evaluate_flat, evaluate_regular_flat, evaluate_triangle, evaluate_zigzag
from analysis.swing_detector import SwingPoint

SIMPLE = {"zigzag", "expanded_flat", "running_flat", "regular_flat", "triangle"}
PAIRS = {
    ("zigzag", "expanded_flat"),
    ("zigzag", "running_flat"),
    ("zigzag", "regular_flat"),
    ("expanded_flat", "expanded_flat"),
    ("expanded_flat", "running_flat"),
    ("expanded_flat", "regular_flat"),
    ("running_flat", "expanded_flat"),
    ("running_flat", "running_flat"),
    ("running_flat", "regular_flat"),
    ("regular_flat", "expanded_flat"),
    ("regular_flat", "running_flat"),
    ("regular_flat", "regular_flat"),
    ("expanded_flat", "zigzag"),
    ("running_flat", "zigzag"),
    ("regular_flat", "zigzag"),
    ("zigzag", "triangle"),
    ("expanded_flat", "triangle"),
    ("running_flat", "triangle"),
    ("regular_flat", "triangle"),
}


def _complete(count) -> bool:
    return count is not None and count.status == "complete"


def leg_pattern(points: list[SwingPoint]) -> str | None:
    if len(points) >= 6 and _complete(evaluate_triangle(points[:6])):
        return "triangle"
    if len(points) >= 4 and _complete(evaluate_zigzag(points[:4])):
        return "zigzag"
    if len(points) >= 4:
        flat = evaluate_flat(points[:4])
        if _complete(flat):
            return flat.pattern
        regular = evaluate_regular_flat(points[:4])
        if _complete(regular):
            return "regular_flat"
    return None


def _leg_size(pattern: str) -> int:
    return 6 if pattern == "triangle" else 4


def _try_leg(swings: list[SwingPoint], start: int) -> tuple[str, int] | None:
    for size in (6, 4):
        end = start + size - 1
        if end >= len(swings):
            continue
        pattern = leg_pattern(swings[start : end + 1])
        if pattern is None:
            continue
        if _leg_size(pattern) != size and not (pattern == "triangle" and size == 6):
            continue
        if pattern != "triangle" and size != 4:
            continue
        return pattern, end
    return None


def combination_allowed(legs: list[str]) -> bool:
    """Каталог TE: не больше одного зигзага и одного треугольника, треугольник последний."""
    zigzags = sum(1 for item in legs if item == "zigzag")
    triangles = [index for index, item in enumerate(legs) if item == "triangle"]
    if zigzags > 1 or len(triangles) > 1:
        return False
    if triangles and triangles[0] != len(legs) - 1:
        return False
    return True


def _allowed_double(w: str, x: str, y: str) -> bool:
    if w == "triangle" or not combination_allowed([w, x, y]):
        return False
    if w == "zigzag" and y == "zigzag":
        return False
    return (w, y) in PAIRS


def classify_window(swings: list[SwingPoint]) -> dict | None:
    """Ищет одну комбинацию на переданной цепочке свингов."""
    if len(swings) < 8:
        return None
    first = _try_leg(swings, 0)
    if first is None:
        return None
    w_pattern, w_end = first
    second = _try_leg(swings, w_end)
    if second is None:
        return None
    x_pattern, x_end = second
    third = _try_leg(swings, x_end)
    if third is None:
        return {
            "pattern": "combination_candidate",
            "label": "W-X",
            "status": "developing",
            "legs": [w_pattern, x_pattern],
            "note": "Видно начало сочетания. Класс W-X-Y ещё не подтверждён.",
        }
    y_pattern, y_end = third
    if w_pattern == "zigzag" and x_pattern == "zigzag" and y_pattern == "zigzag":
        return {
            "pattern": "double_zigzag",
            "label": "двойной зигзаг",
            "status": "complete" if y_end == len(swings) - 1 else "developing",
            "legs": [w_pattern, x_pattern, y_pattern],
            "note": "Два зигзага подряд — двойной зигзаг, не двойная тройка.",
        }
    if not _allowed_double(w_pattern, x_pattern, y_pattern):
        return None
    result = {
        "pattern": "double_three",
        "label": "W-X-Y",
        "status": "complete",
        "legs": [w_pattern, x_pattern, y_pattern],
        "note": "Двойная тройка W-X-Y. Треугольник, если есть, стоит в конце.",
    }
    if y_end >= len(swings) - 1:
        return result
    fourth = _try_leg(swings, y_end)
    if fourth is None:
        result["status"] = "developing"
        result["note"] = "Двойная тройка уже видна. Дальнейшие свинги ещё не сложились в продолжение."
        return result
    x2_pattern, x2_end = fourth
    fifth = _try_leg(swings, x2_end)
    if fifth is None:
        result["status"] = "developing"
        result["note"] = "Двойная тройка уже видна. Продолжение до W-X-Y-X-Z ещё не подтверждено."
        return result
    z_pattern, _z_end = fifth
    legs = [w_pattern, x_pattern, y_pattern, x2_pattern, z_pattern]
    if not combination_allowed(legs):
        return None
    if z_pattern == "triangle" and y_pattern == "triangle":
        return result
    result.update(
        {
            "pattern": "triple_three",
            "label": "W-X-Y-X-Z",
            "legs": legs,
            "note": "Тройная тройка W-X-Y-X-Z. Это редкая модель каталога TE.",
        }
    )
    return result


def find_combinations(swings: list[SwingPoint], limit: int = 3) -> list[dict]:
    found: list[dict] = []
    confirmed = [point for point in swings if point.confirmed_idx is not None]
    seen: set[tuple] = set()
    for start in range(max(0, len(confirmed) - 8), -1, -1):
        item = classify_window(confirmed[start:])
        if item is None or item["pattern"] == "combination_candidate":
            continue
        key = (item["pattern"], tuple(item["legs"]), confirmed[start].idx)
        if key in seen:
            continue
        seen.add(key)
        item = dict(item)
        item["start_idx"] = confirmed[start].idx
        item["start"] = confirmed[start].timestamp
        span = start
        for leg in item.get("legs") or []:
            span += 5 if leg == "triangle" else 3
        span = min(max(span, start), len(confirmed) - 1)
        item["end"] = confirmed[span].timestamp
        item["points"] = [
            {"timestamp": str(point.timestamp), "price": float(point.price)}
            for point in confirmed[start : span + 1]
        ]
        found.append(item)
        if len(found) >= limit:
            break
    return found
