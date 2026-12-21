"""Пояснение ограниченной проверки старшей и младшей разметки."""
from __future__ import annotations

from analysis.mtf import expected_slot_direction, htf_alignment, nested_in_parent


def explain_nesting(child, parent) -> dict[str, str]:
    result = {"time": "unknown", "direction": "unknown", "role": "unknown", "structure": "unknown"}
    if (child is None or parent is None or getattr(child, "status", None) in {"unlabeled", "invalid"}
            or getattr(parent, "status", None) in {"unlabeled", "invalid"}):
        return result
    try:
        time_result = nested_in_parent(child, parent)
    except (AttributeError, TypeError, ValueError):
        time_result = None
    # Для завершённой старшей волны отсутствие конца младшей модели не доказывает,
    # что она целиком находится внутри границ.
    if (time_result is True and getattr(parent, "current_wave_status", None) == "complete"
            and not ((getattr(child, "points", None) or [{}])[-1].get("timestamp"))):
        time_result = None
    result["time"] = "compatible" if time_result is True else "incompatible" if time_result is False else "unknown"
    if (getattr(parent, "direction", None) not in {"UP", "DOWN"}
            or getattr(child, "direction", None) not in {"UP", "DOWN"}
            or not getattr(parent, "current_wave", None)):
        return result
    expected = expected_slot_direction(parent)
    if expected not in {"UP", "DOWN"}:
        return result
    result["direction"] = "compatible" if child.direction == expected else "incompatible"
    # Общая функция объединяет время, направление и роль. Роль можно отделить
    # только когда первые два пункта уже совместимы; иначе она остаётся неизвестной.
    if result["time"] == result["direction"] == "compatible":
        try:
            alignment = htf_alignment(child, parent)
        except (AttributeError, TypeError, ValueError):
            alignment = None
        result["role"] = "compatible" if alignment == 1.0 else "incompatible" if alignment == 0.0 else "unknown"
    return result


def nesting_note(details: dict[str, str]) -> str:
    labels = {
        "time": {"compatible": "Время: известные границы совместимы",
                 "incompatible": "Время: известные границы не совпадают",
                 "unknown": "Время: недостаточно данных"},
        "direction": {"compatible": "направление внутри дневной волны совпадает с ожидаемым",
                      "incompatible": "направление внутри дневной волны не совпадает с ожидаемым",
                      "unknown": "направление внутри дневной волны не определено"},
        "role": {"compatible": "роль допустима по упрощённой проверке",
                 "incompatible": "роль не подходит по упрощённой проверке",
                 "unknown": "роль отдельно не установлена"},
    }
    return "; ".join(labels[key][details[key]] for key in ("time", "direction", "role")) + "."
