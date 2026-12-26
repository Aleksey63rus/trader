"""Пояснения только по зафиксированным результатам поиска, не прогноз."""
from __future__ import annotations

import re
from analysis.labels_ru import direction_ru, pattern_ru
from analysis.te_checklist import evaluate_checklist

_RESULT = {"PASS": "выполнено", "FAIL": "нарушено", "UNKNOWN": "не проверено",
           "NOT_APPLICABLE": "не применяется"}

_PRIMARY_MODEL = {"flat": "расширенная или бегущая плоскость"}
_RULE = {
    "w2_holds_w1_start": "волна 2 не должна проходить начало 1",
    "w3_exceeds_w1": "волна 3 должна проходить конец 1",
    "w4_retraces_less_than_w3": "откат волны 4 должен быть меньше всей волны 3",
    "w4_no_overlap_w1": "волна 4 импульса не должна заходить в зону 1",
    "w4_overlaps_w1": "волна 4 диагонали должна заходить в зону 1",
    "w4_holds_before_w2_end": "волна 4 диагонали не должна проходить конец 2",
    "w3_not_shortest": "волна 3 не должна быть самой короткой",
    "b_not_beyond_a_start": "B не должна проходить начало A",
    "c_passes_a_end": "C должна проходить конец A",
    "x_not_beyond_w_start": "X не должна проходить начало W",
    "y_passes_w_end": "Y должна проходить конец W",
    "shape": "форма диагонали должна соответствовать допустимой",
    "w5_passes_w3": "волна 5 должна проходить конец 3",
    "no_truncation": "усечение в этом виде диагонали не допускается",
}


def _rule_label(rule: str) -> str:
    if rule in _RULE:
        return _RULE[rule]
    match = re.fullmatch(r"w([1-5])_(motive_extreme|end_extreme|internal)", rule)
    if match:
        number, kind = match.groups()
        return {
            "motive_extreme": f"конец движущей волны {number} должен быть экстремумом её участка",
            "end_extreme": f"конец волны {number} диагонали должен быть экстремумом её участка",
            "internal": f"внутреннее строение волны {number} должно соответствовать правилам",
        }[kind]
    return "условие движка «" + rule + "»"


def _example(bucket: dict, key: str) -> str:
    points = bucket.get("examples", {}).get(key) or []
    if not points:
        return ""
    return "; пример точек: " + ", ".join(str(p.get("timestamp")) for p in points)


def _primary_lines(report: dict) -> list[str]:
    groups = [report.get(key) for key in ("primary_impulse", "primary_corrections", "primary_diagonal")]
    if not all(group is not None for group in groups):
        return ["Причины первичного отсева для этого расчёта не сохранены."]
    lines = ["Первичный поиск: одна и та же последовательность точек пробуется для разных моделей и разных её продолжений. Это число попыток, а не самостоятельных прогнозов."]
    for group in groups:
        for model, bucket in sorted(group.items()):
            name = _PRIMARY_MODEL.get(model) or pattern_ru(model)
            lines.append(f"{name}: попыток {bucket['attempts']}, нарушений с отказом {bucket['invalid']}.")
            for reason, number in sorted(bucket["no_model"].items()):
                lines.append(f"  Модель не создана: {reason} — {number}" + _example(bucket, "none:" + reason) + ".")
            for rule, number in sorted(bucket["fail_rules"].items()):
                label = _rule_label(rule)
                lines.append(f"  Нарушено: {label} — {number}" + _example(bucket, "rule:" + rule) + ".")
            for reason, number in sorted(bucket.get("invalid_reasons", {}).items()):
                lines.append(f"  Отказ без записанного FAIL: {reason} — {number}" + _example(bucket, "invalid:" + reason) + ".")
    lines.append("У одной попытки может быть несколько нарушений; их количества нельзя складывать как число разных вариантов.")
    excluded = report.get("precheck_excluded")
    if excluded is not None:
        lines.append("Перед структурной очередью отдельно исключены: не поддерживаемые очередью комбинации — "
                     f"{excluded['unsupported_pattern']}, особое перекрытие — {excluded['overlap_exception']}, "
                     f"иной статус — {excluded['other_status']}.")
    return lines


def _rank_lines(report: dict) -> list[str]:
    candidates = report.get("rank_candidates")
    short = report.get("rank_shortlist_steps")
    final = report.get("rank_final_steps")
    if candidates is None or short is None or final is None:
        return ["Пошаговый порядок для этого расчёта не сохранён."]
    first = short[0]["order"] if short else []
    numbers = {key: index + 1 for index, key in enumerate(first)}
    lines = ["Порядок допущенных вариантов: номера обозначают конкретные сочетания точек, не вероятность."]
    for key in first:
        item = candidates[key]
        initial = report.get("rank_preliminary", {}).get(key)
        position = f", место в предварительном списке {initial['position']}" if initial else ""
        lines.append(f"  №{numbers[key]}: {pattern_ru(item['pattern'])}, {direction_ru(item['direction'])}, "
                     f"последняя точка {item['last']}, индексы точек {', '.join(map(str, item['points']))}{position}.")
    mode = report.get("rank_mode")
    score_key = {"score": "наличие и величину балла признаков", "score_coverage": "наличие и произведение балла на покрытие", "rules": "без использования балла"}.get(mode, "ключ балла выбранного режима")
    lines.append(f"Сортировка по ключам сравнивает по очереди {score_key}, число выполненных правил, приоритет типа, расстояние до отмены и индексы точек; равные значения сохраняют прежний порядок. Балл не является вероятностью.")
    lines.append("Затем отдельно поднимаются варианты у последнего подтверждённого экстремума, затем прошедшие чек-лист; среди измеримых импульсов одной группы чек-листа места дополнительно меняет гармония волн 2 и 4. Эти перестановки могут изменить порядок предыдущего шага.")
    for label, steps in (("До отбора", short), ("После добавления контекста", final)):
        lines.append(label + ":")
        previous = None
        for step in steps:
            order = step["order"]
            if order != previous or step is steps[-1]:
                lines.append("  " + step["stage"] + ": " + (", ".join("№" + str(numbers[key]) for key in order) or "нет вариантов") + ".")
            previous = order
    if final:
        for left, right in zip(final[-1]["order"], final[-1]["order"][1:]):
            reason = None
            for steps in (final, short):
                for previous, current in reversed(list(zip(steps, steps[1:]))):
                    before, after = previous["order"], current["order"]
                    if left in before and right in before and left in after and right in after and before.index(left) > before.index(right) and after.index(left) < after.index(right):
                        stage = current["stage"]
                        reason = {
                            "последний экстремум": "предпочтение последнему подтверждённому экстремуму",
                            "чек-лист": "предпочтение варианту с пройденным чек-листом",
                            "гармония": "перестановка измеримых импульсов по гармонии",
                            "сортировка по ключам": "сортировка по ключам; значения сравнения приведены ниже",
                        }.get(stage, stage)
                        break
                if reason:
                    break
            if reason is None:
                reason = "порядок уже существовал при их допуске и последующие шаги его не изменили"
            lines.append(f"  №{numbers[left]} выше №{numbers[right]}: {reason}.")
    factor_sets = (
        ("В предварительном списке", {key: item["factors"] for key, item in report.get("rank_preliminary", {}).items()}),
        ("До отбора", report.get("rank_shortlist_factors", {})),
        ("После контекста", report.get("rank_final_factors", {})),
    )
    for label, factors in factor_sets:
        for candidate in first:
            factor = factors.get(candidate)
            if factor is None:
                continue
            score = "не рассчитан" if factor["score"] is None else f"{factor['score']:.4f}"
            coverage = "не рассчитано" if factor.get("coverage") is None else f"{factor['coverage']:.4f}"
            distance = "не определено" if factor["distance"] is None else f"{factor['distance']:.4f}"
            latest = "не установлен" if factor["latest"] is None else "да" if factor["latest"] else "нет"
            harmony = "не измерена" if factor["harmony"] is None else f"{factor['harmony']:.4f}"
            lines.append(f"  {label}, №{numbers[candidate]}: балл {score}, покрытие {coverage}; выполнено правил {factor['passed']}; приоритет типа {factor['priority']} (меньше выше); расстояние до отмены {distance}; последний экстремум: {latest}; чек-лист пройден: {'да' if factor['proven'] else 'нет'}; гармония {harmony}.")
    return lines


def _checked_alternatives(report: dict) -> list[dict] | None:
    items = report.get("accepted_before_context")
    if items is None:
        return None
    alternatives = []
    for index, item in enumerate(items, 1):
        verdict = {"pass": "пройден", "open": "открыт", "fail": "нарушен"}.get(item.get("checklist_verdict"), "не установлен")
        title = f"№{index}: {pattern_ru(item.get('pattern'))}, {direction_ru(item.get('direction'))}"
        confirmed = item.get("structure_confirmed") is True and item.get("checklist_verdict") == "pass"
        state = {"complete": "форма завершена", "developing": "форма развивается"}.get(item.get("status"), "состояние не установлено")
        lines = [f"{state.capitalize()}; чек-лист: {verdict}; полное строение {'подтверждено' if confirmed else 'не подтверждено'}. Статус до старшего контекста."]
        for number, point in enumerate(item.get("points") or [], 1):
            kind = {"HIGH": "максимум", "LOW": "минимум"}.get(point.get("kind"), "не установлен")
            lines.append(f"Точка {number}: {point.get('timestamp', 'дата неизвестна')}, значение {point.get('price', 'неизвестно')}, {kind}.")
        checks = item.get("checklist_items") or []
        if not checks:
            lines.append("Пункты чек-листа не сохранены.")
        for check in checks:
            lines.append(f"{check.get('label', 'Пункт правила')}: {_RESULT.get(check.get('result'), 'не проверено')}.")
        fields = ("pattern", "direction", "status", "degree", "current_wave", "current_wave_status",
                  "structure_confirmed", "checklist_verdict", "checklist_items", "rule_results",
                  "points", "source_rules", "rules_version")
        record = {field: item.get(field) for field in fields}
        alternatives.append({"title": title, "lines": lines, "record": record})
    return alternatives


def explain_search(report: dict | None, counts: list) -> dict:
    if not report or "eligible_count" not in report:
        return {"available": False, "summary": "Подробности поиска для этого расчёта не сохранены.",
                "lines": [], "rejected": []}
    eligible = report["eligible_count"]
    unchecked = report["unchecked_count"]
    recent_left = report["recent_unchecked_count"]
    summary = (
        f"После предварительного поиска осталось {eligible} кандидатов для возможной структурной проверки; "
        f"основная очередь проверила {report['inspected']}, очередь последнего экстремума — "
        f"{report['recent_inspected']}. Без структурной проверки осталось {unchecked}, "
        f"из них у последнего экстремума — {recent_left}. Это не число правильных или неверных моделей."
    )
    if "completed_inspected" in report:
        summary += (f" Очередь недавно завершённых импульсов проверила {report['completed_inspected']}; "
                    f"в ней осталось непроверенных {report['completed_unchecked_count']}.")
    lines = []
    if "accepted_before_context" in report:
        lines.append(f"Структурную проверку прошли {len(report['accepted_before_context'])} вариантов; "
                     "предварительные снимки доступны в результате до применения старшего контекста. "
                     "Дисковый кэш может сохранить их до очистки, если запись прошла успешно; открытый чек-лист не доказывает структуру.")
    if report.get("inspect_cap") is not None:
        lines.append(f"Предел структурных проверок каждой очереди: {report['inspect_cap']}.")
    if "completed_inspected" in report:
        lines.append("Недавний завершённый импульс ищется у двух последних подтверждённых экстремумов; "
                     "одному допущенному варианту выделяется место среди вариантов. "
                     "Если порядок экстремумов в свече неизвестен, очередь не запускается.")
    if report.get("max_search_swings") is not None and report.get("max_skip_pivots") is not None:
        lines.append(
            f"Поиск импульсов: окно до {report['max_search_swings']} экстремумов, "
            f"допускается до {report['max_skip_pivots']} пропусков. Это настройки поиска."
        )
    for key, label in (
        ("swing_window_hit", "Окно последних подтверждённых экстремумов"),
        ("skip_limit_hit", "Предел пропусков в поиске импульса"),
        ("correction_skip_limit_hit", "Предел пропусков в поиске коррекций"),
        ("diagonal_skip_limit_hit", "Предел пропусков в поиске диагоналей"),
    ):
        state = report.get(key)
        text = "сработал" if state is True else "не отмечен" if state is False else "сведения отсутствуют"
        lines.append(f"{label}: {text}.")
    if report.get("latest_swing") is None:
        lines.append("Последний экстремум однозначно не установлен; отдельный добор по нему не выполнен.")
    for count in counts:
        if count.role not in {"primary", "alternate"} or count.status == "unlabeled":
            continue
        role = "Основной" if count.role == "primary" else "Другой"
        title = f"{role}: {pattern_ru(count.pattern)}, {direction_ru(count.direction)}."
        verdict = count.checklist_verdict
        if verdict == "pass":
            title += " Чек-лист пройден."
        elif verdict == "open":
            title += " Чек-лист открыт: неизвестное не является выполненным."
        else:
            title += " Результат чек-листа не установлен."
        if not count.structure_confirmed:
            title += " Полное внутреннее строение не подтверждено."
        lines.append(title)
        items = count.checklist_items or evaluate_checklist(count)["items"]
        for item in items:
            lines.append(f"  {item.get('label', 'Пункт правила')}: {_RESULT.get(item.get('result'), 'не проверено')}.")
    rejected = []
    for item in report.get("rejected_checked", []):
        failed = [str(c.get("label")) for c in item.get("checklist_items", [])
                  if c.get("result") == "FAIL" and c.get("label")]
        hard = [str(c.get("rule")) for c in item.get("rule_results", [])
                if c.get("result") == "FAIL" and c.get("rule")]
        points = item.get("points") or []
        end = str(points[-1].get("timestamp", "")) if points else ""
        title = f"{pattern_ru(item.get('pattern'))}, {direction_ru(item.get('direction'))}"
        if end:
            title += f", последняя точка {end}"
        detail = "; ".join(failed) if failed else (
            "нарушенные условия движка: " + ", ".join(hard) if hard else
            "структурная проверка не допустила вариант; конкретная причина не сохранена"
        )
        rejected.append(title + ": " + detail + ".")
    return {"available": True, "summary": summary, "lines": lines, "rejected": rejected,
            "primary_lines": _primary_lines(report), "rank_lines": _rank_lines(report),
            "checked_alternatives": _checked_alternatives(report)}
