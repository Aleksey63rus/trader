"""Диагностика исторических частот по времени. python -m research.check_scenario_history"""
from __future__ import annotations

import json
from collections import Counter

from analysis.evidence import validation_summary
from analysis.scenario_timeline import H, POLICY, REPORTS, RESOLVED, SYMBOLS, archive, history_at, timeline


def evaluate_period(issues, dates, year):
    predictions = []
    eligible = compared = crossed = 0
    available_from = 0
    for issue in issues:
        i = issue.index
        if dates[i].year != year or not issue.group:
            continue
        if i+H >= len(dates) or dates[i+H].year != year:
            crossed += 1
            continue
        if issue.outcome not in RESOLVED:
            raise ValueError("Нет исхода при полном сроке наблюдения")
        eligible += 1
        counts = history_at(issues, issue)
        base = history_at(issues, issue, baseline=True)
        if not counts["n"] or not base["n"]:
            continue
        compared += 1
        if i < available_from:
            continue
        available_from = i + H
        predictions.append((issue.key, counts["hits"]/counts["n"], base["hits"]/base["n"], issue.outcome))
    return dict(full=eligible, crosses_end=crossed, comparable=compared, published=0,
                **validation_summary(predictions))


def check_symbol(symbol):
    frame, rows, _, snapshot = archive(symbol)
    issues, _ = timeline(frame, rows)
    outcomes = Counter(x.outcome for x in issues)
    complete = [x for x in issues if x.group and x.index+H < len(frame) and x.outcome in RESOLVED]
    n = len(complete)
    hits = sum(x.outcome == "target_first" for x in complete)
    ambiguous = sum(x.outcome == "ambiguous" for x in complete)
    return dict(snapshot=snapshot, policy=POLICY, outcomes=outcomes, full=n, hits=hits,
                sensitivity=[hits/n, (hits+ambiguous)/n] if n else None,
                diagnostic={year:evaluate_period(issues, frame.index, year) for year in (2025,2026)},
                validated=False)


if __name__ == "__main__":
    result = {s:check_symbol(s) for s in SYMBOLS}
    (REPORTS/"scenario_history.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)
