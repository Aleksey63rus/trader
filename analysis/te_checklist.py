"""Чек-лист https://traderevolution.ru/elliott-tabs.

Текст пунктов записан с живой страницы. Нарушение пункта отменяет вариант.
Пункт о внутреннем составе остаётся непроверенным, если подволны не видны:
для импульса страница допускает вид «палки». Непроверенный пункт не делает
чек-лист пройденным и не красит волну зелёным.
"""
from __future__ import annotations

from analysis.models import WaveCount
from analysis.rules_te import pct_length, wave3_not_shortest

TABS_URL = "https://traderevolution.ru/elliott-tabs"
PASS_COLOR = "#22c55e"
FAIL_COLOR = "#ef4444"
OPEN_PRIMARY = "#f8fafc"
OPEN_ALTERNATE = "#94a3b8"

# Дословные пункты страницы, обе стороны каждой вкладки.
PAGE_CHECKLIST = {
    "impulse": {
        "UP": (
            "Состоит из 5 волн или выглядит как палка",
            "3 пробивает максимум 1",
            "2 не пробивает минимум 1",
            "4 не пробивает минимум 3",
            "4 не заходит в зону 1 (не касается максимума 1)",
            "3 не самая короткая",
            "Волны 1, 3, и 5 импульса также проверены по правилам",
        ),
        "DOWN": (
            "Состоит из 5 волн или выглядит как палка",
            "3 пробивает минимум 1",
            "2 не пробивает максимум 1",
            "4 не пробивает максимум 3",
            "4 не заходит в зону 1 (не касается минимума 1)",
            "3 не самая короткая",
            "Волны 1, 3 и 5 импульса также проверены по правилам",
        ),
    },
    "leading_diagonal": {
        "UP": (
            "3 пробивает максимум 1",
            "5 пробивает максимум 3",
            "2 не пробивает минимум 1",
            "4 не пробивает минимум 3",
            "4 заходит в зону 1 (касается максимума 1)",
            "3<1, 5<3, 4<2 (для расширенной наоборот)",
            "В волнах 2 и 4 отсутствуют боковые коррекции (никаких плоскостей и треугольников)",
        ),
        "DOWN": (
            "3 пробивает минимум 1",
            "5 пробивает минимум 3",
            "2 не пробивает максимум 1",
            "4 не пробивает максимум 3",
            "4 заходит в зону 1 (касается минимума 1)",
            "3<1, 5<3, 4<2 (для расширенной наоборот)",
            "В волнах 2 и 4 отсутствуют боковые коррекции (никаких плоскостей и треугольников)",
        ),
    },
    "ending_diagonal": {
        "UP": (
            "Волны 1, 3 и 5 зигзаги или комбинации зигзагов (не импульсы)",
            "3 пробивает максимум 1",
            "5 пробивает максимум 3 (возможно усечение)",
            "2 не пробивает минимум 1",
            "4 не пробивает минимум 3",
            "4 заходит в зону 1 (касается максимума 1)",
            "3<1, 5<3, 4<2 (для расширенной наоборот)",
            "В волнах 2 и 4 отсутствуют боковые коррекции (никаких плоскостей и треугольников)",
        ),
        "DOWN": (
            "Волны 1, 3 и 5 зигзаги или комбинации зигзагов (не импульсы)",
            "3 пробивает минимум 1",
            "5 пробивает минимум 3 (возможно усечение)",
            "2 не пробивает максимум 1",
            "4 не пробивает максимум 3",
            "4 заходит в зону 1 (касается минимума 1)",
            "3<1, 5<3, 4<2 (для расширенной наоборот)",
            "В волнах 2 и 4 отсутствуют боковые коррекции (никаких плоскостей и треугольников)",
        ),
    },
    "zigzag": {
        "UP": (
            "Волна A состоит из 5 волн (импульс или НДТ)",
            "Волна C состоит из 5 волн (импульс или КДТ)",
            "Волна B не пробивает минимум A",
            "Волна C пробивает максимум",
        ),
        "DOWN": (
            "Волна A состоит из 5 волн (импульс или НДТ)",
            "Волна C состоит из 5 волн (импульс или КДТ)",
            "Волна B не пробивает максимум A",
            "Волна C пробивает минимум A",
        ),
    },
    "double_zigzag": {
        "UP": (
            "Волна W - зигзаг",
            "Волна Y - зигзаг",
            "Волна X не пробивает минимум W",
            "Волна Y пробивает максимум W",
        ),
        "DOWN": (
            "Волна W - зигзаг",
            "Волна Y - зигзаг",
            "Волна X не пробивает максимум W",
            "Волна Y пробивает минимум W",
        ),
    },
    "flat": {
        "UP": (
            "Волна B пробивает минимум волны A",
            "Волна A состоит из трёх волн (зигзаг, двойной зигзаг или плоскость)",
            "Волна B состоит из трёх волн (зигзаг, двойной зигзаг или плоскость)",
            "Волна C состоит из пяти волн (импульс или КДТ)",
        ),
        "DOWN": (
            "Волна B пробивает максимум волны A",
            "Волна A состоит из трёх волн (зигзаг, двойной зигзаг или плоскость)",
            "Волна B состоит из трёх волн (зигзаг, двойной зигзаг или плоскость)",
            "Волна C состоит из пяти волн (импульс или КДТ)",
        ),
    },
    "triangle": {
        "UP": (
            "Внутренние волны только зигзаги или двойные зигзаги",
            "Окончание волны C ниже окончания волны A",
            "Окончание волны E ниже окончания волны C",
            "Окончание волны D выше окончания волны B",
        ),
        "DOWN": (
            "Внутренние волны только зигзаги или двойные зигзаги",
            "Окончания волны D ниже окончания волны B",
            "Окончание волны C выше окончания волны A",
            "Окончания волны E выше окончания волны C",
        ),
    },
}

_PATTERN_TAB = {
    "impulse": "impulse",
    "leading_diagonal": "leading_diagonal",
    "ending_diagonal": "ending_diagonal",
    "zigzag": "zigzag",
    "double_zigzag": "double_zigzag",
    "expanded_flat": "flat",
    "running_flat": "flat",
    "regular_flat": "regular_flat",
    "triangle": "triangle",
}

# Обычный флет есть в методичке и отсутствует во вкладках самопроверки.
REGULAR_FLAT_CHECKLIST = {
    "UP": (
        "Волна A трёхволновая и не треугольник",
        "Волна B трёхволновая",
        "Волна B не проходит начало A",
        "Волна B откатывает не меньше 90% A",
        "Волна C пятиволновая",
        "Волна C около окончания A",
    ),
    "DOWN": (
        "Волна A трёхволновая и не треугольник",
        "Волна B трёхволновая",
        "Волна B не проходит начало A",
        "Волна B откатывает не меньше 90% A",
        "Волна C пятиволновая",
        "Волна C около окончания A",
    ),
}

GUIDE_TRIANGLE_CHECKLIST = {
    "UP": (
        "Внутренние волны обычно зигзаги или двойные зигзаги",
        "Границы соответствуют симметричному, восходящему, нисходящему или расширяющемуся треугольнику",
    ),
    "DOWN": (
        "Внутренние волны обычно зигзаги или двойные зигзаги",
        "Границы соответствуют симметричному, восходящему, нисходящему или расширяющемуся треугольнику",
    ),
}


def _item(label: str, result: str) -> dict[str, str]:
    return {"label": label, "result": result}


def _prices(count: WaveCount) -> list[float]:
    return [float(point["price"]) for point in count.points]


def _rule_map(count: WaveCount) -> dict[str, str]:
    return {item["rule"]: item["result"] for item in count.rule_results}


def _from_rule(rules: dict[str, str], name: str) -> str:
    return rules.get(name, "UNKNOWN")


def _beyond(direction: str, price: float, level: float) -> bool:
    return price > level if direction == "UP" else price < level


def _holds(direction: str, price: float, level: float) -> bool:
    return price >= level if direction == "UP" else price <= level


def _retraces_less(direction: str, price: float, level: float) -> bool:
    return price > level if direction == "UP" else price < level


def _enters_zone(direction: str, extreme: float, level: float) -> bool:
    return extreme <= level if direction == "UP" else extreme >= level


def _range_extreme(count: WaveCount, wave_no: int, want_high: bool) -> float | None:
    for item in count.wave_ranges:
        if int(item.get("wave", 0)) == wave_no:
            key = "high" if want_high else "low"
            if item.get(key) is not None:
                return float(item[key])
    return None


def _internal(rules: dict[str, str], *names: str) -> str:
    found = [rules[name] for name in names if name in rules]
    if any(item == "FAIL" for item in found):
        return "FAIL"
    if found and all(item == "PASS" for item in found):
        return "PASS"
    return "UNKNOWN"


def _shape_result(prices: list[float]) -> str:
    if len(prices) < 6:
        return "UNKNOWN"
    lengths = [pct_length(prices[i], prices[i + 1]) for i in range(5)]
    if any(item is None for item in lengths):
        return "FAIL"
    l1, l2, l3, l4, l5 = lengths
    contracting = l3 < l1 and l4 < l2 and l5 < l3
    expanding = l3 > l1 and l4 > l2 and l5 > l3
    return "PASS" if contracting or expanding else "FAIL"


def _impulse_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    prices = _prices(count)
    rules = _rule_map(count)
    direction = count.direction
    items = []
    if len(prices) >= 6:
        items.append(_item(labels[0], "PASS"))
    elif len(prices) >= 2:
        items.append(_item(labels[0], "UNKNOWN"))
    else:
        items.append(_item(labels[0], "UNKNOWN"))

    if len(prices) >= 4:
        extreme = _range_extreme(count, 3, direction == "UP")
        ok = _beyond(direction, prices[3], prices[1]) and (extreme is None or _beyond(direction, extreme, prices[1]))
        items.append(_item(labels[1], "PASS" if ok else "FAIL"))
    else:
        items.append(_item(labels[1], _from_rule(rules, "w3_exceeds_w1")))

    if len(prices) >= 3:
        extreme = _range_extreme(count, 2, direction == "DOWN")
        ok = _holds(direction, prices[2], prices[0]) and (extreme is None or _holds(direction, extreme, prices[0]))
        items.append(_item(labels[2], "PASS" if ok else "FAIL"))
    else:
        items.append(_item(labels[2], _from_rule(rules, "w2_holds_w1_start")))

    if len(prices) >= 5:
        extreme = _range_extreme(count, 4, direction == "DOWN")
        ok = _retraces_less(direction, prices[4], prices[2]) and (
            extreme is None or _retraces_less(direction, extreme, prices[2])
        )
        items.append(_item(labels[3], "PASS" if ok else "FAIL"))
    else:
        items.append(_item(labels[3], _from_rule(rules, "w4_retraces_less_than_w3")))

    if len(prices) >= 5:
        extreme = _range_extreme(count, 4, direction == "DOWN")
        overlap = _enters_zone(direction, prices[4], prices[1]) or (
            extreme is not None and _enters_zone(direction, extreme, prices[1])
        )
        items.append(_item(labels[4], "FAIL" if overlap else "PASS"))
    else:
        items.append(_item(labels[4], _from_rule(rules, "w4_no_overlap_w1")))

    l1 = pct_length(prices[0], prices[1]) if len(prices) >= 2 else None
    l3 = pct_length(prices[2], prices[3]) if len(prices) >= 4 else None
    l5 = pct_length(prices[4], prices[5]) if len(prices) >= 6 else None
    items.append(_item(labels[5], wave3_not_shortest(l1, l3, l5) if len(prices) >= 4 else "UNKNOWN"))
    items.append(_item(labels[6], _internal(rules, "w1_internal", "w3_internal", "w5_internal")))
    return items


def _diagonal_items(count: WaveCount, labels: tuple[str, ...], *, ending: bool) -> list[dict[str, str]]:
    prices = _prices(count)
    rules = _rule_map(count)
    direction = count.direction
    items: list[dict[str, str]] = []
    shift = 1 if ending else 0
    if ending:
        items.append(_item(labels[0], _internal(rules, "w1_internal", "w3_internal", "w5_internal")))

    if len(prices) >= 4:
        extreme = _range_extreme(count, 3, direction == "UP")
        ok = _beyond(direction, prices[3], prices[1]) and (extreme is None or _beyond(direction, extreme, prices[1]))
        items.append(_item(labels[shift], "PASS" if ok else "FAIL"))
    else:
        items.append(_item(labels[shift], _from_rule(rules, "w3_exceeds_w1")))

    if len(prices) >= 6:
        passed = _beyond(direction, prices[5], prices[3])
        if ending:
            items.append(_item(labels[shift + 1], "PASS"))
        else:
            items.append(_item(labels[shift + 1], "PASS" if passed else "FAIL"))
    else:
        items.append(_item(labels[shift + 1], "UNKNOWN"))

    if len(prices) >= 3:
        extreme = _range_extreme(count, 2, direction == "DOWN")
        held = _holds(direction, prices[2], prices[0]) and (extreme is None or _holds(direction, extreme, prices[0]))
        items.append(_item(labels[shift + 2], "PASS" if held else "FAIL"))
    else:
        items.append(_item(labels[shift + 2], _from_rule(rules, "w2_holds_w1_start")))

    if len(prices) >= 5:
        extreme = _range_extreme(count, 4, direction == "DOWN")
        held = _retraces_less(direction, prices[4], prices[2]) and (
            extreme is None or _retraces_less(direction, extreme, prices[2])
        )
        items.append(_item(labels[shift + 3], "PASS" if held else "FAIL"))
    else:
        items.append(_item(labels[shift + 3], _from_rule(rules, "w4_holds_before_w2_end")))

    if len(prices) >= 5:
        # Заход в зону 1 считается по концу волны 4, а не по пропущенному экстремуму внутри участка.
        items.append(_item(labels[shift + 4], "PASS" if _enters_zone(direction, prices[4], prices[1]) else "FAIL"))
    else:
        items.append(_item(labels[shift + 4], _from_rule(rules, "w4_overlaps_w1")))

    items.append(_item(labels[shift + 5], _shape_result(prices)))
    items.append(_item(labels[shift + 6], _internal(rules, "w2_internal", "w4_internal")))
    return items


def _zigzag_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    prices = _prices(count)
    rules = _rule_map(count)
    direction = count.direction
    items = [
        _item(labels[0], _internal(rules, "a_internal")),
        _item(labels[1], _internal(rules, "c_internal")),
    ]
    if len(prices) >= 3:
        items.append(_item(labels[2], "PASS" if _holds(direction, prices[2], prices[0]) else "FAIL"))
    else:
        items.append(_item(labels[2], "UNKNOWN"))
    if len(prices) >= 4:
        items.append(_item(labels[3], "PASS" if _beyond(direction, prices[3], prices[1]) else "FAIL"))
    else:
        items.append(_item(labels[3], "UNKNOWN"))
    return items


def _double_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    prices = _prices(count)
    rules = _rule_map(count)
    direction = count.direction
    items = [
        _item(labels[0], _from_rule(rules, "w_is_zigzag")),
        _item(labels[1], _from_rule(rules, "y_is_zigzag")),
    ]
    if len(prices) >= 3:
        items.append(_item(labels[2], "PASS" if _holds(direction, prices[2], prices[0]) else "FAIL"))
    else:
        items.append(_item(labels[2], "UNKNOWN"))
    if len(prices) >= 4:
        items.append(_item(labels[3], "PASS" if _beyond(direction, prices[3], prices[1]) else "FAIL"))
    else:
        items.append(_item(labels[3], "UNKNOWN"))
    return items


def _flat_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    prices = _prices(count)
    rules = _rule_map(count)
    direction = count.direction
    if len(prices) >= 3:
        broken = prices[2] < prices[0] if direction == "UP" else prices[2] > prices[0]
        first = "PASS" if broken else "FAIL"
    else:
        first = "UNKNOWN"
    return [
        _item(labels[0], first),
        _item(labels[1], _internal(rules, "a_internal")),
        _item(labels[2], _internal(rules, "b_internal")),
        _item(labels[3], _internal(rules, "c_internal")),
    ]


def _regular_flat_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    from analysis.rules_te import retracement_ratio
    from config import FIB_TOLERANCE

    prices = _prices(count)
    rules = _rule_map(count)
    items = [
        _item(labels[0], _internal(rules, "a_internal")),
        _item(labels[1], _internal(rules, "b_internal")),
    ]
    if len(prices) >= 3:
        holds = prices[2] >= prices[0] if count.direction == "UP" else prices[2] <= prices[0]
        items.append(_item(labels[2], "PASS" if holds else "FAIL"))
        retrace = retracement_ratio(prices[0], prices[1], prices[2])
        items.append(_item(labels[3], "PASS" if retrace is not None and retrace >= 0.90 else "FAIL"))
    else:
        items.extend((_item(labels[2], "UNKNOWN"), _item(labels[3], "UNKNOWN")))
    items.append(_item(labels[4], _internal(rules, "c_internal")))
    if len(prices) >= 4:
        span = abs(prices[1] - prices[0])
        near = span > 0 and abs(prices[3] - prices[1]) <= max(span * FIB_TOLERANCE, 1e-12)
        items.append(_item(labels[5], "PASS" if near else "FAIL"))
    else:
        items.append(_item(labels[5], "UNKNOWN"))
    return items


def _triangle_kind(count: WaveCount) -> str | None:
    for item in count.position_evidence:
        text = str(item)
        if text.startswith("треугольник "):
            return text.split()[1]
    prices = _prices(count)
    if len(prices) < 6:
        return None
    a, b, c, d, e = prices[1], prices[2], prices[3], prices[4], prices[5]
    if count.direction == "UP":
        c_beyond, d_beyond, e_beyond = c > a, d < b, e > c
        c_holds, d_holds, e_holds = c <= a, d >= b, e <= c
    else:
        c_beyond, d_beyond, e_beyond = c < a, d > b, e < c
        c_holds, d_holds, e_holds = c >= a, d <= b, e >= c
    from config import FIB_TOLERANCE

    span = abs(b - a) or abs(a) * FIB_TOLERANCE
    top = abs(d - b) <= span * FIB_TOLERANCE
    bottom = abs(c - a) <= span * FIB_TOLERANCE
    if c_beyond and d_beyond and e_beyond:
        return "expanding"
    if c_holds and e_holds and top:
        return "ascending"
    if d_holds and e_holds and bottom:
        return "descending"
    if c_holds and d_holds and e_holds:
        return "symmetric"
    return None


def _triangle_items(count: WaveCount, labels: tuple[str, ...]) -> list[dict[str, str]]:
    rules = _rule_map(count)
    items = [_item(labels[0], _from_rule(rules, "triangle_internal"))]
    if len(count.points) < 6:
        items.append(_item(labels[1], "UNKNOWN"))
        return items
    kind = _triangle_kind(count)
    items.append(_item(labels[1], "PASS" if kind in {"symmetric", "ascending", "descending", "expanding"} else "FAIL"))
    return items


def evaluate_checklist(count: WaveCount) -> dict:
    """Сверяет счёт с чек-листом страницы. verdict: pass, fail, open или none."""
    tab = _PATTERN_TAB.get(count.pattern)
    direction = "UP" if str(count.direction).upper() == "UP" else "DOWN"
    if tab is None or count.status == "unlabeled" or len(count.points) < 2:
        return {"tab": tab, "direction": direction, "verdict": "none", "items": []}
    if tab == "regular_flat":
        labels = REGULAR_FLAT_CHECKLIST[direction]
        items = _regular_flat_items(count, labels)
    elif tab == "triangle":
        labels = GUIDE_TRIANGLE_CHECKLIST[direction]
        items = _triangle_items(count, labels)
    else:
        labels = PAGE_CHECKLIST[tab][direction]
        if tab == "impulse":
            items = _impulse_items(count, labels)
        elif tab == "leading_diagonal":
            items = _diagonal_items(count, labels, ending=False)
        elif tab == "ending_diagonal":
            items = _diagonal_items(count, labels, ending=True)
        elif tab == "zigzag":
            items = _zigzag_items(count, labels)
        elif tab == "double_zigzag":
            items = _double_items(count, labels)
        else:
            items = _flat_items(count, labels)
    if any(item["result"] == "FAIL" for item in items) or count.status == "invalid":
        verdict = "fail"
    elif count.status == "complete" and items and all(item["result"] == "PASS" for item in items):
        verdict = "pass"
    else:
        verdict = "open"
    return {"tab": tab, "direction": direction, "verdict": verdict, "items": items}


def _is_internal_label(label: str) -> bool:
    markers = (
        "палка",
        "проверены",
        "боковые",
        "зигзаг",
        "состоит из",
        "Внутренние",
        "Волна W",
        "Волна Y -",
        "трёхволновая",
        "пятиволновая",
        "около окончания",
    )
    return any(marker in label for marker in markers)


def apply_checklist(count: WaveCount) -> WaveCount:
    result = evaluate_checklist(count)
    count.checklist_verdict = result["verdict"]
    count.checklist_items = result["items"]
    if result["verdict"] == "fail" and count.status != "unlabeled":
        count.status = "invalid"
        count.structure_confirmed = False
    return count


def wave_line_color(count: WaveCount, *, primary: bool) -> str:
    verdict = count.checklist_verdict or evaluate_checklist(count)["verdict"]
    if verdict == "fail" or count.status == "invalid" or count.role == "rejected":
        return FAIL_COLOR
    if verdict == "pass":
        return PASS_COLOR
    return OPEN_PRIMARY if primary else OPEN_ALTERNATE


def checklist_note(count: WaveCount | None) -> str:
    if count is None or count.status == "unlabeled":
        return "Чек-лист TE: подходящий вариант не найден, волна отмечается красным, если есть непрошедшая разметка."
    result = evaluate_checklist(count)
    if result["verdict"] == "none":
        return ""
    failed = [item["label"] for item in result["items"] if item["result"] == "FAIL"]
    if result["verdict"] == "fail":
        return "Чек-лист TE не пройден: " + "; ".join(failed)
    if result["verdict"] == "pass":
        return "Чек-лист TE пройден, волна зелёная."
    open_items = [item["label"] for item in result["items"] if item["result"] == "UNKNOWN"]
    if open_items:
        return "Чек-лист TE не доказан, волна не зелёная. Не проверено: " + "; ".join(open_items)
    return "Чек-лист TE ещё не закрыт: модель не завершена или часть правил пока нельзя проверить."
