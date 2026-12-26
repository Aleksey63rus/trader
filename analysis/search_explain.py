"""Пояснения только по зафиксированным результатам поиска, не прогноз."""
from __future__ import annotations

from analysis.labels_ru import direction_ru, pattern_ru
from analysis.te_checklist import evaluate_checklist

_RESULT = {"PASS": "выполнено", "FAIL": "нарушено", "UNKNOWN": "не проверено",
           "NOT_APPLICABLE": "не применяется"}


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
    lines = []
    if report.get("inspect_cap") is not None:
        lines.append(f"Предел структурных проверок каждой очереди: {report['inspect_cap']}.")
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
    lines.append("Первичная генерация не сохраняет причины отказа всех отброшенных до этой проверки вариантов.")
    return {"available": True, "summary": summary, "lines": lines, "rejected": rejected}
