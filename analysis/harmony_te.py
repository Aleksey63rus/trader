"""Гармония, иерархия и окно возможностей по урокам Trader Evolution.

Автор не задаёт числовой порог сопоставимости волн 2 и 4. Программа измеряет
долю меньшей волны к большей по длине и по времени и использует её только
для ранжирования. Отсутствие числа не превращается в запрет счёта.
"""
from __future__ import annotations

import pandas as pd

from analysis.entry_confirm import confirmation_state
from analysis.models import WaveCount
from analysis.swing_detector import find_swings
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK

COMBINATION = {"combination_candidate", "complex_zigzag"}


def _point_span(points: list[dict], left: int, right: int) -> tuple[float, int] | None:
    if left < 0 or right >= len(points) or right <= left:
        return None
    start, end = points[left], points[right]
    try:
        length = abs(float(end["price"]) - float(start["price"]))
        bars = abs(int(end["idx"]) - int(start["idx"]))
    except (KeyError, TypeError, ValueError):
        return None
    if length <= 0 or bars <= 0:
        return None
    return length, bars


def _ratio(left: float, right: float) -> float | None:
    if left <= 0 or right <= 0:
        return None
    return min(left, right) / max(left, right)


def impulse_harmony(count: WaveCount) -> dict[str, float] | None:
    """Сопоставимость волн 2 и 4 завершённого или почти завершённого импульса."""
    if count.pattern != "impulse" or len(count.points) < 5:
        return None
    wave2 = _point_span(count.points, 1, 2)
    wave4 = _point_span(count.points, 3, 4)
    if wave2 is None or wave4 is None:
        return None
    price = _ratio(wave2[0], wave4[0])
    time = _ratio(float(wave2[1]), float(wave4[1]))
    if price is None or time is None:
        return None
    return {"price": price, "time": time, "score": (price + time) / 2.0}


def harmony_rank_value(count: WaveCount) -> float:
    measured = impulse_harmony(count)
    return 0.0 if measured is None else measured["score"]


def prefer_harmony(counts: list[WaveCount]) -> list[WaveCount]:
    """Среди импульсов одной группы доказанности выше ставит более сопоставимые волны 2 и 4."""
    proven = [count for count in counts if count.checklist_verdict == "pass"]
    rest = [count for count in counts if count.checklist_verdict != "pass"]
    return _reorder_impulses(proven) + _reorder_impulses(rest)


def _reorder_impulses(counts: list[WaveCount]) -> list[WaveCount]:
    slots = [index for index, count in enumerate(counts) if impulse_harmony(count) is not None]
    if len(slots) < 2:
        return counts
    ordered = sorted((counts[index] for index in slots), key=harmony_rank_value, reverse=True)
    result = list(counts)
    for slot, count in zip(slots, ordered):
        result[slot] = count
    return result


def harmony_note(count: WaveCount) -> str:
    if count.pattern != "impulse":
        return "Гармония волн 2 и 4 относится к импульсу."
    if len(count.points) < 5:
        return "Волна 4 ещё не завершена, поэтому гармонию волн 2 и 4 пока не измеряют."
    measured = impulse_harmony(count)
    if measured is None:
        return "Длину или длительность волн 2 и 4 измерить нельзя."
    return (
        f"Волны 2 и 4 сопоставимы по длине на {measured['price']:.0%} "
        f"и по времени на {measured['time']:.0%}. "
        "Автор не задаёт числовой порог: это ранжирование, не запрет счёта и не вероятность."
    )


def hierarchy_note(count: WaveCount, fine: list | None) -> str:
    """Старшие коррекции обычно крупнее младших. Нарушение не отменяет счёт."""
    if count.pattern != "impulse" or len(count.points) < 3:
        return "Иерархия коррекций проверяется на импульсе, когда видны волна 2 и младшие откаты."
    senior = _point_span(count.points, 1, 2)
    if senior is None:
        return "Длину волны 2 измерить нельзя."
    if not fine:
        return "Младшие коррекции не видны, иерархия остаётся непроверенной."
    junior = _largest_junior_correction(count, fine)
    if junior is None:
        return "Внутри соседних звеньев нет отдельной младшей коррекции для сравнения с волной 2."
    if senior[0] + 1e-12 >= junior:
        return "Волна 2 не меньше младших коррекций соседних звеньев. Иерархия здесь соблюдена как рекомендация."
    return (
        "Младшая коррекция крупнее волны 2. Автор считает иерархию обычной, но не абсолютной: "
        "счёт из-за этого не отменяется."
    )


def _largest_junior_correction(count: WaveCount, fine: list) -> float | None:
    spans: list[float] = []
    bounds = [(0, 1)]
    if len(count.points) >= 4:
        bounds.append((2, 3))
    for left, right in bounds:
        start = int(count.points[left]["idx"])
        end = int(count.points[right]["idx"])
        inside = [point for point in fine if start <= int(point.idx) <= end]
        for index in range(len(inside) - 1):
            length = abs(float(inside[index + 1].price) - float(inside[index].price))
            if length > 0:
                spans.append(length)
    return max(spans) if spans else None


def _fine_from_frame(frame: pd.DataFrame | None):
    if frame is None or len(frame) == 0:
        return None
    source = frame if "datetime" in frame.columns else frame.reset_index(names="datetime")
    return find_swings(
        source,
        lookback=FINE_LOOKBACK,
        atr_period=ATR_PERIOD,
        atr_multiplier=ATR_MULTIPLIER,
    )


def opportunity_window(
    primary: WaveCount | None,
    higher: WaveCount | None = None,
    frame: pd.DataFrame | None = None,
    fine_swings=None,
) -> dict[str, str | bool]:
    """Окно анализа. Сделки не предлагаются даже при открытом окне."""
    if primary is None or primary.status == "unlabeled":
        return {"open": False, "reason": "нет допустимого счёта"}
    if primary.pattern in COMBINATION:
        return {"open": False, "reason": "комбинация не становится основным счётом и не выпускает сценарий"}
    if primary.checklist_verdict != "pass":
        return {"open": False, "reason": "чек-лист не пройден, строение не доказано"}
    if primary.status != "complete" or not primary.structure_confirmed:
        return {"open": False, "reason": "модель ещё не завершена или строение не подтверждено"}
    if higher is None or higher.status == "unlabeled" or not higher.structure_confirmed:
        return {"open": False, "reason": "нет подтверждённого старшего контекста"}
    swings = fine_swings if fine_swings is not None else _fine_from_frame(frame)
    confirmed, reason = confirmation_state(primary, frame, swings)
    return {"open": confirmed, "reason": reason}


def opportunity_note(
    primary: WaveCount | None,
    higher: WaveCount | None = None,
    frame: pd.DataFrame | None = None,
    fine_swings=None,
) -> str:
    window = opportunity_window(primary, higher, frame, fine_swings)
    if window["open"]:
        return f"Окно возможностей открыто для анализа: {window['reason']}."
    return f"Окно возможностей закрыто: {window['reason']}."
