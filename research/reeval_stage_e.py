"""Пересчёт исходов по уже сохранённым эпизодам. Поиск гипотез не повторяется."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import load_history
from analysis.research_e import evaluate_episode, summarize
from research.run_stage_e import save_result

OUT = ROOT / "research" / "stage_e"


def _tupleize(value):
    if isinstance(value, list):
        return tuple(_tupleize(item) for item in value)
    return value


def reeval(symbol: str) -> dict:
    frame, _name, _source = load_history(symbol)
    summary = json.loads((OUT / f"{symbol}_summary.json").read_text(encoding="utf-8"))
    episodes = json.loads((OUT / f"{symbol}_episodes.json").read_text(encoding="utf-8"))
    evaluated = {}
    for name, rows in episodes.items():
        fixed = []
        for row in rows:
            if "identity" in row:
                row["identity"] = _tupleize(row["identity"])
            fixed.append(evaluate_episode(frame, row))
        evaluated[name] = fixed
    observations = summary["analyzed_bars"]
    summary["episodes"] = evaluated
    summary["summary"] = {
        name: summarize(
            rows,
            observations,
            sum(item["observations"] for item in rows if item["kind"] == "unlabeled"),
        )
        for name, rows in evaluated.items()
    }
    summary["reevaluated"] = True
    save_result(summary)
    return summary


if __name__ == "__main__":
    for symbol in sys.argv[1:] or ["SBER"]:
        result = reeval(symbol)
        print(symbol, {name: result["summary"][name]["target_first"] for name in result["summary"]})
