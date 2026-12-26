"""Пояснения к счёту для рабочего графика. Ранжирование движка не меняется."""
from __future__ import annotations

import pandas as pd

from analysis.combination_te import find_combinations
from analysis.labels_ru import direction_ru, pattern_ru
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from config import PATTERN_PRIORITY

DEGREE_RU = {
    "primary": "первичная",
    "intermediate": "промежуточная",
    "minor": "младшая",
    "minute": "минутная",
}
MOTIVE = {"impulse", "leading_diagonal", "ending_diagonal"}


def degree_ru(value: str | None) -> str:
    return DEGREE_RU.get(str(value or ""), "степень не указана")


def _passed(count: WaveCount) -> int:
    return sum(1 for rule in count.rule_results if rule.get("result") == "PASS")


def rank_reason(primary: WaveCount | None, alternate: WaveCount | None) -> str:
    if primary is None or primary.status == "unlabeled":
        return "Основной счёт не выбран: подходящая модель не найдена в пределах выполненного поиска."
    if alternate is None:
        return "Запасного счёта нет. Основной вариант стоит один."
    reasons = []
    if primary.points and alternate.points and int(primary.points[-1]["idx"]) > int(alternate.points[-1]["idx"]):
        reasons.append("основной заканчивается на более поздней подтверждённой точке")
    if primary.score is not None and alternate.score is not None and primary.score != alternate.score:
        if primary.score > alternate.score:
            reasons.append("у основного выше балл совпадения признаков")
        else:
            reasons.append("балл запасного выше, но рабочий порядок смотрит ещё и на другие ключи")
    if _passed(primary) != _passed(alternate):
        reasons.append(
            "у основного больше выполненных проверок"
            if _passed(primary) > _passed(alternate)
            else "у запасного больше выполненных проверок"
        )
    left = PATTERN_PRIORITY.get(primary.pattern, 99)
    right = PATTERN_PRIORITY.get(alternate.pattern, 99)
    if left != right:
        reasons.append(
            "при равных прочих ключах более строгая модель стоит выше более мягкой"
            if left < right
            else "более мягкая модель оказалась выше по баллу или числу проверок"
        )
    if not reasons:
        reasons.append("счета близки, порядок задан устойчивым сравнением точек")
    return (
        f"Основной счёт — {pattern_ru(primary.pattern)}, {direction_ru(primary.direction)}. "
        f"При сопоставлении вариантов: {', '.join(reasons)}. Это не полное объяснение порядка; балл не является вероятностью."
    )


def channel_lines(count: WaveCount, frame: pd.DataFrame) -> dict | None:
    if count.pattern not in MOTIVE or len(count.points) < 5:
        return None
    p2, p3, p4 = count.points[2], count.points[3], count.points[4]
    if int(p4["idx"]) == int(p2["idx"]):
        return None
    slope = (float(p4["price"]) - float(p2["price"])) / (int(p4["idx"]) - int(p2["idx"]))
    last = min(len(frame) - 1, max(int(count.points[-1]["idx"]), int(p4["idx"])))
    xs = []
    base = []
    upper = []
    for idx in range(int(p2["idx"]), last + 1):
        xs.append(frame.index[idx])
        base.append(float(p2["price"]) + slope * (idx - int(p2["idx"])))
        upper.append(float(p3["price"]) + slope * (idx - int(p3["idx"])))
    return {"x": xs, "base": base, "upper": upper}


def truncation_note(count: WaveCount) -> str:
    if not count.truncated:
        return ""
    if count.truncation_confirmed:
        return "Волна 5 усечена: экстремум волны 3 не обновлён, внутренняя структура это подтверждает."
    return "Похоже на усечение волны 5, но внутренняя структура ещё не подтверждена."


def parallel_readings(found: list[WaveCount]) -> list[str]:
    impulse = next(
        (
            item for item in found
            if item.pattern in MOTIVE and item.status == "developing" and str(item.current_wave) in {"1", "2"}
        ),
        None,
    )
    correction = next(
        (
            item for item in found
            if item.pattern in {"zigzag", "expanded_flat", "running_flat", "regular_flat"}
            and item.status == "developing"
            and str(item.current_wave) in {"A", "B"}
        ),
        None,
    )
    lines = []
    if impulse is not None:
        lines.append(
            f"Чтение 1–2: {pattern_ru(impulse.pattern)}, {direction_ru(impulse.direction)}, волна {impulse.current_wave}."
        )
    if correction is not None:
        lines.append(
            f"Чтение A–B: {pattern_ru(correction.pattern)}, {direction_ru(correction.direction)}, волна {correction.current_wave}."
        )
    if impulse is not None and correction is not None:
        lines.append("Оба чтения держатся рядом, пока правила не отделят импульс от коррекции.")
    return lines


def discriminator_note(found: list[WaveCount], primary: WaveCount | None) -> str:
    groups = {
        "impulse": [item for item in found if item.pattern == "impulse" and item.status in {"complete", "developing"}],
        "diagonal": [item for item in found if item.pattern in {"leading_diagonal", "ending_diagonal"} and item.status in {"complete", "developing"}],
        "triangle": [item for item in found if item.pattern == "triangle" and item.status in {"complete", "developing"}],
    }
    if not all(groups.values()):
        return ""
    def span(item: WaveCount) -> tuple[int, int]:
        indexes = [int(point["idx"]) for point in item.points]
        return min(indexes), max(indexes)
    impulse_span = span(groups["impulse"][0])
    diagonal_span = span(groups["diagonal"][0])
    triangle_span = span(groups["triangle"][0])
    overlap = not (
        impulse_span[1] < diagonal_span[0] or diagonal_span[1] < impulse_span[0]
        or impulse_span[1] < triangle_span[0] or triangle_span[1] < impulse_span[0]
    )
    if not overlap:
        return ""
    chosen = pattern_ru(primary.pattern) if primary is not None else "модель не выбрана"
    return (
        "На пересекающемся окне прошли импульс, диагональ и треугольник. "
        f"Сейчас показан вариант «{chosen}». Более мягкая модель не должна побеждать только потому, что её правила слабее."
    )


def stability_note(current: WaveCount | None, previous: WaveCount | None) -> str:
    if current is None or current.status == "unlabeled":
        return "Устойчивость не считается: текущего счёта нет."
    if previous is None or previous.status == "unlabeled":
        return "На предыдущем подтверждённом пивоте счёта ещё не было. Это новое чтение."
    same = (
        current.pattern == previous.pattern
        and current.direction == previous.direction
        and current.points
        and previous.points
        and int(current.points[0]["idx"]) == int(previous.points[0]["idx"])
    )
    if same:
        return (
            f"Счёт держится с предыдущего пивота: {pattern_ru(current.pattern)}, "
            f"{direction_ru(current.direction)}, волна {current.current_wave}."
        )
    return (
        f"Счёт сменился после предыдущего пивота. Было: {pattern_ru(previous.pattern)}, "
        f"{direction_ru(previous.direction)}. Стало: {pattern_ru(current.pattern)}, {direction_ru(current.direction)}."
    )


def _ru_day(value) -> str:
    text = str(value or "")[:10]
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return f"{text[8:10]}.{text[5:7]}.{text[0:4]}"
    return text


def combination_notes(swings: list[SwingPoint]) -> list[str]:
    notes = []
    for item in find_combinations(swings):
        legs = ", ".join(pattern_ru(leg) for leg in item["legs"])
        start = item.get("start")
        end = item.get("end")
        prefix = f"{item['label']}"
        if start:
            prefix = f"{prefix} с {_ru_day(start)}"
        if end:
            prefix = f"{prefix} по {_ru_day(end)}"
        notes.append(f"{prefix}: {legs}. {item['note']}")
    if not notes:
        notes.append("Разобранной комбинации W-X-Y или W-X-Y-X-Z на последних свингах нет.")
    return notes


def previous_prefix(frame: pd.DataFrame, swings: list[SwingPoint]) -> pd.DataFrame | None:
    confirmed = [
        point for point in swings
        if point.confirmed_idx is not None and point.confirmed_idx < len(frame) - 1
    ]
    if len(confirmed) < 2:
        return None
    end = int(confirmed[-1].confirmed_idx)
    if end < 30:
        return None
    return frame.iloc[: end + 1]
