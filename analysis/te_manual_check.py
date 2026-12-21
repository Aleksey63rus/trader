"""Ручная проверка выбранных точек; не меняет автоматический волновой поиск."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pattern:
    title: str
    labels: tuple[str, ...]


PATTERNS = {
    "impulse": Pattern("Импульс", ("Начало", "1", "2", "3", "4", "5")),
    "leading_contracting": Pattern("Начальная сужающаяся диагональ", ("Начало", "1", "2", "3", "4", "5")),
    "ending_contracting": Pattern("Конечная сужающаяся диагональ", ("Начало", "1", "2", "3", "4", "5")),
    "leading_expanding": Pattern("Начальная расширяющаяся диагональ", ("Начало", "1", "2", "3", "4", "5")),
    "ending_expanding": Pattern("Конечная расширяющаяся диагональ", ("Начало", "1", "2", "3", "4", "5")),
    "zigzag": Pattern("Зигзаг", ("Начало", "A", "B", "C")),
    "double_zigzag": Pattern("Двойной зигзаг", ("Начало", "W", "X", "Y")),
    "regular_flat": Pattern("Обычный флет", ("Начало", "A", "B", "C")),
    "expanded_flat": Pattern("Расширенный флет", ("Начало", "A", "B", "C")),
    "running_flat": Pattern("Бегущий флет", ("Начало", "A", "B", "C")),
    "symmetric_triangle": Pattern("Симметричный треугольник", ("Начало", "A", "B", "C", "D", "E")),
    "horizontal_triangle": Pattern("Треугольник с горизонтальной стороной", ("Начало", "A", "B", "C", "D", "E")),
    "expanding_triangle": Pattern("Расширяющийся треугольник", ("Начало", "A", "B", "C", "D", "E")),
}

COMBINATION_MODELS = {
    "double_zigzag": ("Двойной зигзаг", ("W", "X", "Y")),
    "double_three": ("Двойная тройка", ("W", "X", "Y")),
    "triple_three": ("Тройная тройка", ("W", "X1", "Y", "X2", "Z")),
}
CORRECTION_FORMS = {
    "unknown": "Пока неизвестно",
    "zigzag": "Зигзаг",
    "flat": "Флет",
    "triangle": "Треугольник",
    "double_zigzag": "Двойной зигзаг",
    "combination": "Другая комбинация",
}


def _result(label: str, result: str, detail: str = "") -> dict[str, str]:
    return {"label": label, "result": result, "detail": detail}


def _strict(value: float, boundary: float, greater: bool, label: str) -> dict[str, str]:
    if value == boundary:
        return _result(label, "UNKNOWN", "Точки совпадают: граница требует отдельного разбора.")
    return _result(label, "PASS" if (value > boundary) == greater else "FAIL")


def _relative_comparison(points: list[float], left: int, right: int, greater: bool, label: str) -> dict[str, str]:
    raw_left, raw_right = abs(points[left + 1] - points[left]), abs(points[right + 1] - points[right])
    pct_left, pct_right = raw_left / points[left], raw_right / points[right]
    if raw_left == raw_right or pct_left == pct_right:
        return _result(label, "UNKNOWN", "Равные длины находятся на границе правила.")
    raw_ok = (raw_left > raw_right) == greater
    pct_ok = (pct_left > pct_right) == greater
    if raw_ok != pct_ok:
        return _result(label, "UNKNOWN", "Сравнение в цене и процентах даёт разный результат; источник не уточняет способ.")
    return _result(label, "PASS" if raw_ok else "FAIL", "Сравнение в цене и процентах совпало.")


def _third_not_shortest(points: list[float]) -> dict[str, str]:
    raw = [abs(points[i + 1] - points[i]) for i in (0, 2, 4)]
    pct = [length / points[i] for length, i in zip(raw, (0, 2, 4))]
    raw_ok = raw[1] >= min(raw[0], raw[2])
    pct_ok = pct[1] >= min(pct[0], pct[2])
    if raw_ok != pct_ok:
        return _result("Третья волна не самая короткая", "UNKNOWN", "В цене и процентах результат различается; нужна проверка способа измерения.")
    return _result("Третья волна не самая короткая", "PASS" if raw_ok else "FAIL", "Сравнение в цене и процентах совпало.")


def check_points(pattern: str, prices: list[float]) -> dict:
    """Проверяет только выбранные пользователем окончания, без свечей и подволнового анализа.

    Совпадение границ оставляется неопределённым там, где источник не задаёт
    однозначную классификацию. Проверка не присваивает шансы и не пишет в БД.
    """
    spec = PATTERNS.get(pattern)
    if spec is None:
        raise ValueError("Неизвестная модель.")
    if len(prices) != len(spec.labels):
        raise ValueError(f"Для этой модели нужны {len(spec.labels)} точки.")
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0 for x in prices):
        raise ValueError("Цены должны быть конечными положительными числами.")
    prices = [float(x) for x in prices]
    if prices[1] == prices[0]:
        raise ValueError("Первая волна должна иметь ненулевую длину.")
    sign = 1 if prices[1] > prices[0] else -1
    q = [sign * (x - prices[0]) for x in prices]
    alternating = all((q[i] - q[i - 1]) * (1 if i % 2 else -1) > 0 for i in range(1, len(q)))
    results = [_result("Соседние отрезки чередуют направление", "PASS" if alternating else "FAIL")]
    if not alternating:
        results.append(_result("Остальные условия", "UNKNOWN", "Сначала уточните порядок и направление выбранных точек."))
        return {"pattern": spec.title, "direction": "вверх" if sign > 0 else "вниз", "checks": results}

    if pattern == "impulse":
        results.extend([
            _result("Окончание второй не проходит начало первой", "PASS" if q[2] >= 0 else "FAIL"),
            _result("Третья проходит окончание первой", "PASS" if q[3] > q[1] else "FAIL"),
            _result("Окончание четвёртой не касается первой", "PASS" if q[4] > q[1] else "FAIL", "Промежуточные свечи не проверены; в тексте методички упоминаются редкие исключения."),
            _third_not_shortest(prices),
            _result("Окончание пятой", "PASS" if q[5] > q[3] else "UNKNOWN", "Если пятая не прошла третью, возможное усечение нужно подтвердить по подволнам."),
        ])
    elif pattern.startswith(("leading_", "ending_")):
        results.extend([
            _result("Окончание второй не проходит начало первой", "PASS" if q[2] >= 0 else "FAIL"),
            _result("Третья проходит окончание первой", "PASS" if q[3] > q[1] else "FAIL"),
            _result("Окончание четвёртой перекрывает первую", "PASS" if q[4] <= q[1] else "FAIL", "Промежуточные свечи не проверены."),
            _strict(q[4], q[2], True, "Окончание четвёртой удерживает конец второй"),
        ])
        greater = pattern.endswith("expanding")
        relation = "длиннее" if greater else "короче"
        results.extend([
            _relative_comparison(prices, 2, 0, greater, f"Третья {relation} первой"),
            _relative_comparison(prices, 3, 1, greater, f"Четвёртая {relation} второй"),
            _relative_comparison(prices, 4, 2, greater, f"Пятая {relation} третьей"),
        ])
        if pattern == "ending_contracting":
            results.append(_result("Окончание пятой", "PASS" if q[5] > q[3] else "UNKNOWN", "Возможное усечение конечной диагонали нужно подтвердить по подволнам."))
        else:
            results.append(_result("Пятая проходит окончание третьей", "PASS" if q[5] > q[3] else "FAIL"))
    elif pattern in {"zigzag", "double_zigzag"}:
        labels = ("B", "A", "C") if pattern == "zigzag" else ("X", "W", "Y")
        results.extend([
            _result(f"Окончание {labels[0]} не проходит начало {labels[1]}", "PASS" if q[2] >= 0 else "FAIL"),
            _result(f"{labels[2]} проходит окончание {labels[1]}", "PASS" if q[3] > q[1] else "FAIL"),
        ])
    elif pattern in {"expanded_flat", "running_flat"}:
        results.append(_strict(q[2], 0, False, "B проходит начало A"))
        results.append(_strict(q[3], q[1], pattern == "expanded_flat", "C относительно окончания A"))
    elif pattern == "regular_flat":
        from config import FIB_TOLERANCE

        span = abs(prices[1] - prices[0])
        retrace = abs(prices[2] - prices[1]) / span if span else None
        results.append(_result("B не проходит начало A", "PASS" if q[2] >= 0 else "FAIL"))
        results.append(_result(
            "B откатывает не меньше 90% A",
            "PASS" if retrace is not None and retrace >= 0.90 else "FAIL",
            "Порог 90% взят из слова «обычно» методички.",
        ))
        near = span > 0 and abs(prices[3] - prices[1]) <= span * FIB_TOLERANCE
        results.append(_result(
            "C около окончания A",
            "PASS" if near else "FAIL",
            "Методичка не задаёт число для слова «около»; программа измеряет его допуском длины волны.",
        ))
    elif pattern in {"symmetric_triangle", "horizontal_triangle", "expanding_triangle"}:
        expanding = pattern == "expanding_triangle"
        results.append(_strict(q[3], q[1], expanding, "C относительно A"))
        results.append(_strict(q[5], q[3], expanding, "E относительно C"))
        if pattern == "horizontal_triangle":
            results.append(_result("Сторона B–D горизонтальна", "PASS" if q[4] == q[2] else "UNKNOWN", "Для приблизительного равенства нужен обоснованный допуск."))
        else:
            results.append(_strict(q[4], q[2], not expanding, "D относительно B"))

    results.append(_result("Внутренние волны и положение модели", "UNKNOWN", "Концы волн не показывают подволны, порядок всех свечей и старший контекст."))
    return {"pattern": spec.title, "direction": "вверх" if sign > 0 else "вниз", "checks": results}


def check_combination(pattern: str, forms: list[str]) -> dict:
    """Сверка выбранных форм звеньев без распознавания их по свечам."""
    model = COMBINATION_MODELS.get(pattern)
    if model is None:
        raise ValueError("Неизвестная комбинация.")
    title, labels = model
    if len(forms) != len(labels) or any(form not in CORRECTION_FORMS for form in forms):
        raise ValueError("Выберите форму каждого звена комбинации.")
    pairs = dict(zip(labels, forms))
    main_names = ("W", "Y", "Z") if pattern == "triple_three" else ("W", "Y")
    checks = []
    for index, name in enumerate(main_names):
        form = pairs[name]
        if form == "unknown":
            checks.append(_result(f"Форма {name}", "UNKNOWN", "Тип звена ещё не выбран."))
        elif pattern == "double_zigzag":
            checks.append(_result(f"{name} — зигзаг", "PASS" if form == "zigzag" else "FAIL"))
        else:
            allowed = form in {"zigzag", "flat"} or (form == "triangle" and index == len(main_names) - 1)
            checks.append(_result(f"Форма {name}", "PASS" if allowed else "FAIL", "Треугольник в основных звеньях возможен в конце; вложенная комбинация здесь не подтверждается."))

    for name in ("X1", "X2") if pattern == "triple_three" else ("X",):
        form = pairs[name]
        if form == "unknown":
            checks.append(_result(f"Соединительная {name}", "UNKNOWN", "Тип соединителя пока не выбран."))
        elif pattern == "triple_three" and name == "X1" and form == "triangle":
            checks.append(_result(f"Соединительная {name}", "FAIL", "Источник помещает треугольник тройной комбинации во вторую X или в Z."))
        else:
            checks.append(_result(f"Соединительная {name}", "PASS", "Форма соединителя рассматривается отдельно от основных волн."))

    main = [pairs[name] for name in main_names]
    if pattern != "double_zigzag":
        if "unknown" in main:
            classification = "UNKNOWN"
        else:
            classification = "FAIL" if all(form == "zigzag" for form in main) else "PASS"
        checks.append(_result("Название сочетания", classification, "Если все основные звенья — зигзаги, источник называет модель двойным или тройным зигзагом."))
    checks.append(_result("Подтверждение выбранных форм", "UNKNOWN", "Вы указали названия вручную; их внутреннее строение и границы ещё не проверены."))
    return {"pattern": title, "checks": checks}
