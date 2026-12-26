"""Подписи, ориентиры Фибоначчи, зигзаг и примерная дорисовка волн.

Проекция показывает обычное продолжение по сетке TE. Это не срок и не прогноз,
что цена обязана дойти до уровня.
"""
from __future__ import annotations

from analysis.fib_te import extension_price, retracement_price
from analysis.models import WaveCount
from analysis.rules_te import retracement_ratio

MOTIVE = {"impulse", "leading_diagonal", "ending_diagonal"}
ABC = {"zigzag", "expanded_flat", "running_flat", "regular_flat"}
LETTERS = {
    "zigzag": ("", "A", "B", "C"),
    "expanded_flat": ("", "A", "B", "C"),
    "running_flat": ("", "A", "B", "C"),
    "regular_flat": ("", "A", "B", "C"),
    "triangle": ("", "A", "B", "C", "D", "E"),
    "double_zigzag": ("", "W", "X", "Y"),
}
FIB_RATIOS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
DEGREE_TEXT = {
    "primary": "#f4cf83",
    "intermediate": "#e8edf5",
    "minor": "#8fbfff",
    "minute": "#c4b5fd",
}
MINUTE_MARKS = {
    "1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v",
    "A": "a", "B": "b", "C": "c", "D": "d", "E": "e",
    "W": "w", "X": "x", "Y": "y",
}


def degree_text_color(degree: str | None) -> str:
    return DEGREE_TEXT.get(str(degree or ""), "#e8edf5")


def wave_marker_symbol(pattern: str | None) -> str:
    return "diamond" if str(pattern or "") in MOTIVE else "circle"


def degree_label(label: str, degree: str | None) -> str:
    text = str(label or "")
    if not text:
        return ""
    if degree == "primary":
        return f"[{text}]"
    if degree == "intermediate":
        return f"({text})"
    if degree == "minute":
        return MINUTE_MARKS.get(text, text)
    return text


def point_labels(count: WaveCount) -> list[str]:
    pattern = count.pattern
    if pattern in MOTIVE:
        labels = [""]
        labels.extend(str(number) for number in range(1, len(count.points)))
    else:
        alphabet = LETTERS.get(pattern)
        if alphabet is None:
            labels = [str(index) for index in range(len(count.points))]
        else:
            labels = [alphabet[index] if index < len(alphabet) else "" for index in range(len(count.points))]
    return [degree_label(label, count.degree) for label in labels]


def _price(points: list[dict], index: int) -> float:
    return float(points[index]["price"])


def _bars(points: list[dict], start: int, end: int) -> int:
    return max(1, int(points[end]["idx"]) - int(points[start]["idx"]))


def _leg(label: str, price: float, after_idx: int, bars_ahead: int, ratio: float, note: str) -> dict:
    return {
        "label": label,
        "price": price,
        "after_idx": after_idx,
        "bars_ahead": bars_ahead,
        "ratio": ratio,
        "note": note,
    }


def _wave4_ratio(points: list[dict]) -> float:
    wave2 = retracement_ratio(_price(points, 0), _price(points, 1), _price(points, 2))
    sharp_two = wave2 is not None and wave2 >= 0.5
    return 0.382 if sharp_two else 0.618


def projected_leg(count: WaveCount) -> list[dict]:
    """Дорисовывает незавершённое продолжение. Это ориентир, не обязательная цель."""
    points = count.points
    if count.status in {"invalid", "unlabeled"} or len(points) < 2:
        return []
    if count.current_wave_status == "complete":
        return []
    after_idx = int(points[-1]["idx"])
    if count.pattern in MOTIVE and len(points) == 3:
        wave3 = extension_price(_price(points, 2), _price(points, 0), _price(points, 1), 1.618)
        ratio4 = _wave4_ratio(points)
        wave4 = retracement_price(_price(points, 2), wave3, ratio4)
        wave5 = extension_price(wave4, _price(points, 0), _price(points, 1), 1.0)
        span1 = _bars(points, 0, 1)
        span2 = _bars(points, 1, 2)
        return [
            _leg("3", wave3, after_idx, span1, 1.618, "ориентир волны 3 как 161,8% волны 1"),
            _leg("4", wave4, after_idx, span1 + span2, ratio4, "ориентир волны 4 по чередованию с волной 2"),
            _leg("5", wave5, after_idx, span1 + span2 + span1, 1.0, "ориентир волны 5 как равенство волне 1"),
        ]
    if count.pattern in MOTIVE and len(points) == 4:
        ratio4 = _wave4_ratio(points)
        wave4 = retracement_price(_price(points, 2), _price(points, 3), ratio4)
        span4 = _bars(points, 1, 2)
        wave5 = extension_price(wave4, _price(points, 0), _price(points, 1), 1.0)
        span5 = _bars(points, 0, 1)
        return [
            _leg("4", wave4, after_idx, span4, ratio4, "ориентир волны 4 по чередованию с волной 2"),
            _leg("5", wave5, after_idx, span4 + span5, 1.0, "ориентир волны 5 как равенство волне 1"),
        ]
    if count.pattern in MOTIVE and len(points) == 5 and count.current_wave in {"5", "unknown"}:
        wave5 = extension_price(_price(points, 4), _price(points, 0), _price(points, 1), 1.0)
        return [_leg("5", wave5, after_idx, _bars(points, 0, 1), 1.0, "ориентир конца волны 5")]
    if count.pattern in ABC and len(points) == 2:
        wave_b = retracement_price(_price(points, 0), _price(points, 1), 0.618)
        ratio_c = 1.618 if count.pattern == "expanded_flat" else 1.0
        wave_c = extension_price(wave_b, _price(points, 0), _price(points, 1), ratio_c)
        span = _bars(points, 0, 1)
        return [
            _leg("B", wave_b, after_idx, span, 0.618, "ориентир волны B"),
            _leg("C", wave_c, after_idx, span * 2, ratio_c, "ориентир волны C"),
        ]
    if count.pattern in ABC and len(points) == 3:
        ratio = 1.618 if count.pattern == "expanded_flat" else 1.0
        wave_c = extension_price(_price(points, 2), _price(points, 0), _price(points, 1), ratio)
        return [_leg("C", wave_c, after_idx, _bars(points, 0, 1), ratio, "ориентир волны C")]
    if count.pattern == "double_zigzag" and len(points) == 3:
        wave_y = extension_price(_price(points, 2), _price(points, 0), _price(points, 1), 1.0)
        return [_leg("Y", wave_y, after_idx, _bars(points, 0, 1), 1.0, "ориентир волны Y")]
    return []


def fibonacci_measurement(count: WaveCount) -> dict | None:
    """Прозрачный выбор опорных точек для экранной сетки отката."""
    points = count.points
    if len(points) < 2 or count.status == "unlabeled":
        return None
    if count.status == "complete" and count.pattern in MOTIVE | ABC | {"double_zigzag"}:
        left, right = 0, len(points) - 1
        description = "Всё завершённое движение основного счёта"
    elif count.pattern in MOTIVE and len(points) >= 4:
        left, right = 2, 3
        description = "Волна 3 основного счёта"
    else:
        left, right = 0, 1
        description = "Первое звено основного счёта"
    start, end = _price(points, left), _price(points, right)
    if start == end:
        return None
    return {"description": description, "start": start, "end": end,
            "start_time": str(points[left].get("timestamp", "")),
            "end_time": str(points[right].get("timestamp", "")),
            "status": count.status, "pattern": count.pattern}


def fibonacci_levels(count: WaveCount) -> list[dict]:
    measurement = fibonacci_measurement(count)
    if measurement is None:
        return []
    start, end = measurement["start"], measurement["end"]
    levels = []
    for ratio in FIB_RATIOS:
        levels.append({"ratio": ratio, "price": retracement_price(start, end, ratio)})
    return levels


def alternation_note(count: WaveCount) -> str:
    if count.pattern not in MOTIVE or len(count.points) < 3:
        return "Чередование волн 2 и 4 относится к импульсу и проверяется, когда обе коррекции уже видны."
    wave2 = retracement_ratio(_price(count.points, 0), _price(count.points, 1), _price(count.points, 2))
    if wave2 is None:
        return "Глубину волны 2 посчитать нельзя."
    shape = "резкая" if wave2 >= 0.5 else "боковая"
    named = {item["name"]: item["result"] for item in count.guidelines_hit}
    checked = named.get("alternation")
    if checked == "PASS":
        return f"Волна 2 {shape}. Чередование с волной 4 совпало: формы коррекций различаются."
    if checked == "FAIL":
        return f"Волна 2 {shape}. Чередование с волной 4 не совпало: обе коррекции похожи по форме."
    if len(count.points) < 5:
        return f"Волна 2 {shape}. Волна 4 ещё не завершена, поэтому чередование пока не подтверждено."
    return f"Волна 2 {shape}. Для чередования не хватает внутренней структуры волн 2 и 4."


def volume_note(count: WaveCount, frame) -> str:
    if frame is None or "volume" not in getattr(frame, "columns", []) or frame.empty:
        return "Ряд объёма отсутствует."
    usable = int((frame["volume"] > 0).sum())
    if usable == 0:
        return "Объём в этом ряду нулевой. Оборот value вместо объёма не подставляется."
    points = count.points
    if count.pattern not in MOTIVE or len(points) < 6:
        return "Объём показан на графике. Сравнение волн 3 и 5 доступно после завершённого импульса."
    third = frame["volume"].iloc[int(points[2]["idx"]): int(points[3]["idx"]) + 1]
    fifth = frame["volume"].iloc[int(points[4]["idx"]): int(points[5]["idx"]) + 1]
    if third.empty or fifth.empty or float(third.mean()) <= 0:
        return "Объём волн 3 и 5 сравнить нельзя."
    if float(third.mean()) >= float(fifth.mean()):
        return "Средний объём волны 5 ниже или равен объёму волны 3. Это обычная рекомендация, не правило."
    return "Средний объём волны 5 выше объёма волны 3. Классика чаще читает это как возможное растяжение волны 5."
