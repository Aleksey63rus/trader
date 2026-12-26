"""Ограниченный журнал фактически выполненных решений поиска."""
from __future__ import annotations

def record_primary(stats: dict, model: str, count, *, points=(), none_reason: str = "сочетание точек не образует модель", invalid_reason: str | None = None) -> None:
    """Одна запись на один вызов конструктора; несколько FAIL могут относиться к одной попытке."""
    bucket = stats.setdefault(model, {"attempts": 0, "no_model": {}, "invalid": 0, "fail_rules": {}, "invalid_without_rule": 0, "invalid_reasons": {}, "examples": {}})
    bucket["attempts"] += 1
    def example(key):
        if key not in bucket["examples"]:
            bucket["examples"][key] = [{"idx": int(p.idx), "timestamp": str(p.timestamp)} for p in points]
    if count is None:
        bucket["no_model"][none_reason] = bucket["no_model"].get(none_reason, 0) + 1
        example("none:" + none_reason)
    elif count.status == "invalid":
        bucket["invalid"] += 1
        failures = {str(item["rule"]) for item in count.rule_results if item.get("result") == "FAIL" and item.get("rule")}
        if not failures:
            bucket["invalid_without_rule"] += 1
            if invalid_reason is None and "закрытая свеча нарушила цену отмены" in (count.invalidation_reason or ""):
                invalid_reason = "закрытая свеча после точки нарушила уровень отмены"
            reason = invalid_reason or "конкретная причина не сохранена"
            bucket["invalid_reasons"][reason] = bucket["invalid_reasons"].get(reason, 0) + 1
            example("invalid:" + reason)
        for rule in failures:
            bucket["fail_rules"][rule] = bucket["fail_rules"].get(rule, 0) + 1
            example("rule:" + rule)


def rank_id(count) -> str:
    """Идентичность соответствует точкам и типу; дата используется в отображении отдельно."""
    return repr((count.pattern, count.direction, count.current_wave,
                 tuple((p.get("idx"), p.get("price"), p.get("kind")) for p in count.points)))


def rank_snapshot(name: str, counts: list) -> dict:
    return {"stage": name, "order": [rank_id(c) for c in counts]}
