"""Считать границы перебора опорных точек без тяжёлого повторного исследования."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from analysis.chart_history import load_chart_frame
from analysis.data_fingerprint import data_slice_id
from analysis.event_research import code_fingerprint
from analysis.swing_detector import find_swings
from config import MAX_SEARCH_SWINGS, MAX_SKIP_PIVOTS, RULES_VERSION

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ("X5", "OZPH", "SBER", "SAGO")


def raw_sequence_counts(points, max_skip: int) -> dict[int, int]:
    """Только чередующиеся последовательности поиска импульса, без проверки TE."""
    if max_skip < 0:
        raise ValueError("Число пропускаемых точек не может быть отрицательным")
    previous = [1] * len(points)
    totals = {1: len(points)}
    for length in range(2, 7):
        current = [0] * len(points)
        for start, ways in enumerate(previous):
            for end in range(start + 1, min(len(points), start + max_skip + 2)):
                if points[end].kind != points[start].kind:
                    current[end] += ways
        totals[length] = sum(current)
        previous = current
    return totals


def main() -> None:
    results = []
    for symbol in SYMBOLS:
        frame = load_chart_frame(symbol, "D", as_of="2026-12-18").loc["2025-01-01":]
        points = find_swings(frame.reset_index(names="datetime"))
        current = points[-MAX_SEARCH_SWINGS:]
        expanded = points[-48:]
        results.append({"symbol": symbol, "period_start": str(frame.index[0]), "period_end": str(frame.index[-1]),
                        "daily_slice_sha256": data_slice_id(frame), "confirmed_pivots": len(points),
                        "excluded_from_current_window": max(0, len(points) - len(current)),
                        "first_current_pivot": str(current[0].timestamp) if current else None,
                        "raw_sequences_current": raw_sequence_counts(current, MAX_SKIP_PIVOTS),
                        "raw_sequences_48": raw_sequence_counts(expanded, MAX_SKIP_PIVOTS)})
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "rules_version": RULES_VERSION,
              "code_sha256": code_fingerprint(), "current_swing_limit": MAX_SEARCH_SWINGS,
              "experimental_swing_limit": 48, "skip_limit": MAX_SKIP_PIVOTS,
              "note": "Подсчитаны только чередующиеся последовательности до шести точек, "
                      "до проверки правил TE и ранжирования. Число допустимых моделей и влияние "
                      "предела структурной проверки здесь не исследованы. Рабочие параметры не менялись.",
              "symbols": results}
    folder = ROOT / "research" / "search_space_v1"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8] + ".json")
    with destination.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    for row in results:
        print(row["symbol"], "pivots:", row["confirmed_pivots"], "outside 32:", row["excluded_from_current_window"],
              "6-point sequences:", row["raw_sequences_current"][6], "vs", row["raw_sequences_48"][6])
    print("Report:", destination)


if __name__ == "__main__":
    main()
