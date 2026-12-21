"""Отдельная проверка опорных дат на всех доступных инструментах.

Исходные базы не записываются; каждый запуск создаёт собственный отчёт.
"""
from __future__ import annotations

import json
import argparse
import sqlite3
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

from analysis.history import market_db_path
from market_sessions.calendar import load_evidence
from market_sessions.history import compare_history
from web.routers.scenario_history import LIVE_SYMBOLS

ROOT = Path(__file__).resolve().parents[1]
CHECK_DATES = {"2026-11-04", "2026-11-07", "2026-11-08", "2026-11-28",
               "2026-11-29", "2026-12-05", "2026-12-06"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-year", action="store_true", help="Сверить каждый день 2026 года до конца доступного снимка")
    args = parser.parse_args()
    start = date(2026, 1, 1) if args.full_year else date(2026, 11, 4)
    end = date(2026, 12, 18) if args.full_year else date(2026, 12, 6)
    evidence = load_evidence()
    rows = []
    for symbol in LIVE_SYMBOLS:
        try:
            row = compare_history(market_db_path(symbol), symbol, start, end, evidence)
            if not args.full_year:
                row["days"] = [item for item in row["days"] if item["date"] in CHECK_DATES]
            rows.append(row)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            rows.append({"symbol": symbol, "error": str(exc)})
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "calendar": {"version": evidence["version"], "sha256": evidence["sha256"],
                           "checked_on": evidence["checked_on"]},
              "selection": {"start": start.isoformat(), "end": end.isoformat(), "all_days_shown": args.full_year},
              "note": "Сверка опубликованного расписания и наличия дневной строки; "
                      "отсутствие строки не доказывает отсутствие сделок или ошибку базы. "
                      "Отпечаток выборки включает все дневные строки указанного периода, "
                      "даже если в отчёте показаны только опорные даты.",
              "symbols": rows}
    folder = ROOT / "research" / "session_audit_v1"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                            + "-" + uuid4().hex[:8] + ".json")
    with destination.open("x", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    observations = Counter(day["observation"] for row in rows for day in row.get("days", []))
    print("Отчёт:", destination)
    print("Инструментов:", len(rows), "; ошибки чтения:", sum("error" in row for row in rows))
    print("Наблюдения:", dict(observations))
    if any("error" in row for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
