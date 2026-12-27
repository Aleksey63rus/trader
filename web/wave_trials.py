"""Изолированное сравнение трёх решений этапа 3 на одном закрытом дневном срезе."""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from analysis.count_engine import _refresh_structure
from analysis.harmony_te import impulse_harmony
from analysis.impulse_te import rank_counts
from analysis.indicators import calc_atr
from analysis.labels_ru import pattern_ru, direction_ru
from analysis.search_trace import rank_id
from analysis.swing_detector import find_swings
from analysis.te_checklist import apply_checklist
from analysis.wave_chain import BLOCKED, _complete, _rank
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK
from web.wave_review import _failure, _in_slice, _join_error

POLICY = "stage3-compare-v1"
# Бюджеты отдельной диагностики. Рабочие очереди и публикация не меняются.
EXTRA_LIMIT = 12
REPAIR_LIMIT = 12
DEPTH = 16


def good(c):
    return (c.status in {"complete", "developing"} and c.checklist_verdict != "fail"
            and c.pattern not in BLOCKED and not c.overlap_exception
            and not any(v["result"] == "FAIL" for v in c.rule_results + c.checklist_items))


def supported(c):
    return (good(c) and c.status == "complete" and c.structure_confirmed
            and c.checklist_verdict == "pass" and bool(c.rule_results)
            and all(t["result"] in {"PASS", "NOT_APPLICABLE"} for t in c.rule_results))


def passes(c):
    return {r["rule"] for r in c.rule_results if r["result"] == "PASS"}


def restraint(primary, candidate):
    """Что мешает предпочесть более позднюю точку при сопоставимом строении."""
    if not good(candidate):
        return "Есть нарушение правила или ограничение допуска"
    if candidate.points[-1]["idx"] <= primary.points[-1]["idx"]:
        return "Конец разметки не стал позднее"
    if candidate.pattern != primary.pattern:
        return "Типы моделей различаются"
    if candidate.status != primary.status:
        return "Степень завершённости различается"
    if primary.checklist_verdict != candidate.checklist_verdict:
        return "Итоги чек-листов различаются"
    if primary.structure_confirmed and not candidate.structure_confirmed:
        return "Потеря подтверждения строения"
    if not passes(primary) or not passes(primary).issubset(passes(candidate)):
        return "Не сохранены выполненные правила основного варианта"
    return ""


def rank_trial(counts):
    """Обе перестановки ограничены опубликованными вариантами, ничьи решает исходный порядок."""
    if not counts or not all(good(c) and c.points for c in counts):
        raise ValueError("Нет сопоставимой тройки")
    reasons = [""] + [restraint(counts[0], other) for other in counts[1:]]
    def latest(i):
        return counts[i].points[-1]["idx"]
    fresh = max(range(len(counts)), key=latest)
    guarded = max((i for i, reason in enumerate(reasons) if not reason), key=latest)
    return {"fresh": fresh, "guarded": guarded, "reasons": reasons}


def same(a, b):
    return all(a[k] == b[k] for k in ("idx", "kind", "price", "confirmed_idx"))


def supplemental(counts, ranked, inspected, limit=EXTRA_LIMIT):
    """Сравниваем другие формы на границах самой свежей завершённой модели."""
    complete = [c for c in counts if c.status == "complete" and good(c)]
    if not complete:
        return None, [], 0
    anchor = max(complete, key=lambda c: (c.points[-1]["idx"], c.points[0]["idx"]))
    families = defaultdict(deque)
    seen = {rank_id(c) for c in counts}
    for i, c in enumerate(ranked, 1):
        if (i in inspected or not c.points or c.status != "complete" or not good(c)
                or not same(c.points[-1], anchor.points[-1]) or not same(c.points[0], anchor.points[0])):
            continue
        rid = rank_id(c)
        if rid not in seen:
            families[c.pattern].append((i, c))
            seen.add(rid)
    total = sum(map(len, families.values()))
    # По одному варианту каждого вида за проход. Новые виды идут первыми.
    shown_types = {c.pattern for c in complete if same(c.points[0], anchor.points[0])
                   and same(c.points[-1], anchor.points[-1])}
    turns = deque(sorted(families, key=lambda family: family in shown_types))
    picks = []
    while turns and len(picks) < limit:
        family = turns.popleft()
        picks.append(families[family].popleft())
        if families[family]:
            turns.append(family)
    return anchor, picks, total


class Inspection:
    """Результаты проверок живут только в текущем запросе. Исходные модели не изменяются."""

    def __init__(self, history, found):
        self.history = history
        self.frame = history.reset_index(names="datetime")
        self.fine = find_swings(self.frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD,
                                atr_multiplier=ATR_MULTIPLIER)
        last = calc_atr(self.frame, ATR_PERIOD).iloc[-1]
        self.atr = float(last) if pd.notna(last) else None
        self.checked = {}
        self.by_end = defaultdict(list)
        self.options = {}
        for c in found:
            if c.points:
                self.by_end[c.points[-1]["idx"]].append(c)

    def check(self, candidate):
        if id(candidate) not in self.checked:
            if not _in_slice(candidate, self.history):
                raise ValueError("Точки не совпадают с доступным префиксом")
            c = deepcopy(candidate)
            _refresh_structure(c, self.fine, self.frame, self.atr)
            apply_checklist(c)
            self.checked[id(candidate)] = c
        return self.checked[id(candidate)]

    def connecting(self, following):
        point = following.points[0]
        key = (following.symbol, following.timeframe, point["idx"], point["kind"], point["price"])
        if key not in self.options:
            candidates = [c for c in self.by_end[point["idx"]]
                          if c.points[0]["idx"] < point["idx"] and _complete(c)
                          and not _join_error(c, following, self.history)]
            self.options[key] = sorted(candidates, key=_rank, reverse=True)
        return self.options[key]

    def chain(self, current, mode):
        """Порядок исходного поиска. После отказа ищем замену только на этом стыке."""
        if mode not in {"original", "exact", "flex"}:
            raise ValueError("Неизвестный режим истории")
        if not _in_slice(current, self.history):
            raise ValueError("Текущий счёт не совпадает с рядом")
        result = {"links": [], "breaks": [], "attempts": 0, "stop": "depth"}
        for _ in range(DEPTH):
            options = self.connecting(current)
            if not options:
                result["stop"] = "edge" if current.points[0]["idx"] == 0 else "no_match"
                break
            preferred = self.check(options[0])
            link = preferred
            reason = _failure(preferred)
            if reason:
                start = preferred.points[0]
                entry = {"failed": preferred, "reason": reason, "tries": [], "chosen": None, "shifted": False}
                result["breaks"].append(entry)
                if mode == "original":
                    result["stop"] = "rejected"
                    break
                order = sorted(options[1:], key=lambda c: not same(c.points[0], start))
                for other in order:
                    if mode == "exact" and not same(other.points[0], start):
                        break
                    if result["attempts"] >= REPAIR_LIMIT:
                        result["stop"] = "limit"
                        break
                    if other.overlap_exception or other.pattern in BLOCKED:
                        continue
                    result["attempts"] += 1
                    candidate = self.check(other)
                    failure = _failure(candidate)
                    if not good(candidate) and not failure:
                        failure = "Не выполнены условия допуска"
                    entry["tries"].append((candidate, failure))
                    if not failure:
                        entry["chosen"] = link = candidate
                        entry["shifted"] = not same(candidate.points[0], start)
                        break
                if entry["chosen"] is None:
                    if result["stop"] != "limit":
                        result["stop"] = "no_replacement"
                    break
            if _join_error(link, current, self.history) or _failure(link):
                raise ValueError("Нарушена связность исторической цепочки")
            result["links"].append(link)
            current = link
        result["edge"] = str(self.history.index[current.points[0]["idx"]].date())
        return result


def card(c, history, positions):
    harmony = impulse_harmony(c)
    unknown = [q["rule"] for q in c.rule_results if q["result"] == "UNKNOWN"]
    failed = [q["rule"] for q in c.rule_results if q["result"] == "FAIL"]
    points = [{"i": int(q["idx"]), "date": str(history.index[q["idx"]].date()),
               "kind": q["kind"], "price": q["price"],
               "confirmed": str(history.index[q["confirmed_idx"]].date())} for q in c.points]
    return {"n": positions[rank_id(c)], "name": f"{pattern_ru(c.pattern)} · {direction_ru(c.direction)}",
            "status": c.status, "verdict": c.checklist_verdict, "structure": c.structure_confirmed,
            "supported": supported(c), "points": points, "tail": len(history) - 1 - points[-1]["i"],
            "harmony": harmony and harmony["score"], "score": c.score, "coverage": c.score_coverage,
            "passed": len(passes(c)), "unknown": unknown, "failed": failed,
            "open_items": [e["label"] for e in c.checklist_items if e["result"] == "UNKNOWN"]}


def build_case(history, counts, found, report, *, symbol, day, key, series, extra_limit=EXTRA_LIMIT):
    """Единственная точка входа для снимков и проверки с рабочего графика."""
    if (not report or not counts or counts[0].role != "primary" or history.empty
            or not history.index.is_unique or not history.index.is_monotonic_increasing
            or pd.Timestamp(history.index[-1]).date() > pd.Timestamp(day).date()
            or any(c.symbol != symbol or c.timeframe != "D" or not _in_slice(c, history) for c in counts)):
        raise ValueError("Сценарии и дневные данные не согласованы")
    rank = rank_trial(counts)
    ranked = rank_counts(found, last_price=float(history.close.iloc[-1]), mode=report["rank_mode"])
    positions = {rank_id(c): i for i, c in enumerate(ranked, 1)}
    traced = report["rank_preliminary"]
    inspected = {value["position"] for value in traced.values()}
    if (any(positions.get(k) != v["position"] for k, v in traced.items())
            or [rank_id(c) for c in counts] != report["rank_final_steps"][-1]["order"]
            or not all(rank_id(c) in traced for c in counts)
            or len(inspected) != report["eligible_count"] - report["unchecked_count"]):
        raise ValueError("Не совпал порядок или список проверенных моделей")
    audit = Inspection(history, found)
    original = [card(c, history, positions) for c in counts]
    anchor, picks, available = supplemental(counts, ranked, inspected, limit=extra_limit)
    extras = []
    for n, c in picks:
        checked = audit.check(c)
        if positions[rank_id(checked)] != n or n in inspected:
            raise ValueError("Неверное место дополнительной модели")
        extras.append(card(checked, history, positions))
    links = {}

    def store(c):
        n = positions[rank_id(c)]
        if n not in links:
            links[n] = card(c, history, positions)
        return n

    def trace(c, mode):
        chain = audit.chain(c, mode)
        failures = []
        for issue in chain["breaks"]:
            selected = issue["chosen"]
            failures.append({"failed": store(issue["failed"]), "reason": issue["reason"],
                             "chosen": store(selected) if selected is not None else None,
                             "shifted": issue["shifted"],
                             "tries": [[store(t), why] for t, why in issue["tries"]]})
        return {"links": [store(link) for link in chain["links"]], "edge": chain["edge"],
                "attempts": chain["attempts"], "stop": chain["stop"], "breaks": failures}

    chains = [{mode: trace(c, mode) for mode in ("original", "exact", "flex")} for c in counts]
    all_cards = original + extras + list(links.values())
    left = max(0, min(q["points"][0]["i"] for q in all_cards) - 15)
    candles = [[str(t.date()), *map(float, values)] for t, *values in
               history[["open", "high", "low", "close"]].iloc[left:].itertuples(name=None)]
    return {"policy": POLICY, "key": key, "symbol": symbol, "day": day, "series": series,
            "bars": len(history), "week_count": report.get("htf_bars"), "left": left, "candles": candles,
            "rank": rank, "original": original, "anchor": positions[rank_id(anchor)] if anchor else None,
            "available": available, "checked_before": len(inspected), "unchecked": report["unchecked_count"],
            "extra": extras, "chains": chains, "links": links}


def render(cases, versions):
    env = Environment(loader=FileSystemLoader(Path(__file__).with_name("templates")), autoescape=True)
    env.policies["json.dumps_kwargs"] = {"allow_nan": False, "ensure_ascii": False, "separators": (",", ":")}
    return env.get_template("wave_trials.html").render(
        payload={"cases": cases, "versions": versions, "policy": POLICY,
                 "extra_limit": EXTRA_LIMIT, "repair_limit": REPAIR_LIMIT})
