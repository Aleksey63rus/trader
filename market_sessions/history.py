"""Сверка расписания со строками дневных свечей в режиме только для чтения."""
from __future__ import annotations

import sqlite3
import hashlib
import json
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from market_sessions.calendar import compare_day, session_for
from market_sessions.known_gaps import CONFIRMED_T_DATES, T_WEEKEND_SOURCE


def market_for(symbol: str) -> str:
    if symbol == "IMOEX2":
        return "index"
    if symbol == "IMOEXF":
        return "futures"
    return "stock"


def compare_history(path: Path, symbol: str, start: date, end: date, evidence: dict) -> dict:
    if start > end or (end - start).days > 365 or end == date.max:
        raise ValueError("Выберите период не больше 366 календарных дней")
    if not path.is_file():
        raise FileNotFoundError(symbol)
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as conn:
        # Границы и строки получаются из одной транзакции, даже во время обновления базы.
        conn.execute("BEGIN")
        bounds = conn.execute(
            "SELECT MIN(ts), MAX(ts), COUNT(*) FROM candles WHERE timeframe='D'"
        ).fetchone()
        if not bounds or not bounds[2]:
            raise FileNotFoundError(symbol)
        cursor = conn.execute(
            "SELECT * FROM candles WHERE timeframe='D' AND ts >= ? AND ts < ? ORDER BY ts",
            (start.isoformat(), (end + timedelta(days=1)).isoformat()),
        )
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchall()
        conn.commit()
    first = date.fromisoformat(str(bounds[0])[:10])
    last = date.fromisoformat(str(bounds[1])[:10])
    ts_index = columns.index("ts")
    counts = Counter(str(row[ts_index])[:10] for row in rows)
    snapshot = hashlib.sha256()
    for item in [columns, *rows]:
        snapshot.update((json.dumps(item, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False) + "\n").encode("utf-8"))
    market = market_for(symbol)
    days = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        session = session_for(evidence, market, day)
        count = counts.get(day.isoformat(), 0)
        known_source = (T_WEEKEND_SOURCE if symbol == "T" and day.isoformat() in CONFIRMED_T_DATES and not count else None)
        days.append({"date": day.isoformat(), "session": session,
                     "daily_bars": count, "known_iss_source": known_source,
                     "observation": compare_day(session, count, first <= day <= last)})
    return {"symbol": symbol, "market": market,
            "calendar": {"version": evidence["version"], "sha256": evidence["sha256"],
                         "checked_on": evidence["checked_on"]},
            "selection": {"first": start.isoformat(), "last": end.isoformat(),
                          "bars": len(rows), "sha256": snapshot.hexdigest(),
                          "hash_method": "sqlite-selected-rows-json-v1"},
            "observed_bounds": {"first": first.isoformat(), "last": last.isoformat(),
                                "daily_bars": bounds[2]},
            "days": days}
