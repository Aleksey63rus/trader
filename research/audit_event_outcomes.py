"""Описательный аудит исходов без срока, без публикации вероятности."""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.data_fingerprint import data_slice_id
from analysis.event_research import verified_research
from analysis.history import load_sqlite_daily
from analysis.scenario_timeline import LIVE_POLICY, timeline

OUT = ROOT / "research" / "probability_event_v1"


def describe_nonoverlapping(issues) -> dict:
    """Один основной сценарий в каждый момент; незакрытый учитывается как неизвестный."""
    counts = Counter()
    busy_through = -1
    skipped = 0
    for item in sorted(issues, key=lambda value: value.index):
        if item.role != "primary" or item.outcome not in {"target_first", "invalidated", "ambiguous", "pending"}:
            continue
        if ((item.outcome == "pending") != (item.event_index is None)
                or (item.event_index is not None and item.event_index <= item.index)):
            raise ValueError("Дата исхода не соответствует выпуску сценария.")
        if item.index <= busy_through:
            skipped += 1
            continue
        counts[item.outcome] += 1
        if item.event_index is None:
            # В текущем срезе исход не известен. Поздние пересекающиеся выпуски не независимы.
            busy_through = float("inf")
        else:
            busy_through = item.event_index
    total = sum(counts.values())
    unknown = counts["ambiguous"] + counts["pending"]
    return {
        "n": total,
        "target_first": counts["target_first"],
        "invalidated": counts["invalidated"],
        "ambiguous": counts["ambiguous"],
        "pending": counts["pending"],
        "skipped_overlaps": skipped,
        "observed_bounds": None if not total else [counts["target_first"] / total,
                                                    (counts["target_first"] + unknown) / total],
        "published_validated": False,
        "note": ("Границы описывают только неизвестные исходы этой выборки. Это не доверительный интервал, "
                 "не оценка вероятности конкретного сценария и не проверка на новых данных."),
    }


def audit_symbol(symbol: str) -> dict:
    symbol = symbol.upper()
    frame = load_sqlite_daily(symbol)
    loaded = verified_research(symbol, frame)
    if (loaded is None or loaded[0].get("bars") != len(frame)
            or loaded[0].get("daily_data_sha256") != data_slice_id(frame)):
        return {"symbol": symbol, "status": "unverified_snapshot", "published_validated": False}
    meta, rows = loaded
    issues, _ = timeline(frame, rows, policy=LIVE_POLICY)
    return {"symbol": symbol, "status": "descriptive_only", "policy": LIVE_POLICY,
            "snapshot": meta["snapshot"], "episodes_sha256": meta["episodes_sha256"],
            **describe_nonoverlapping(issues)}


def main() -> None:
    symbols = [symbol.upper() for symbol in sys.argv[1:]]
    if not symbols:
        raise SystemExit("Укажите хотя бы один инструмент.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    destination = OUT / run_id
    destination.mkdir(parents=True, exist_ok=False)
    results = [audit_symbol(symbol) for symbol in symbols]
    (destination / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in results:
        print(row["symbol"], row["status"], "допуск вероятности:", row["published_validated"])
    print("Отдельный аудит:", destination)


if __name__ == "__main__":
    main()
