"""Ранее подтверждённые отдельные пробелы; отсутствие свечи не выводится из календаря."""
from __future__ import annotations

import sqlite3
import math
from pathlib import Path

import pandas as pd

CONFIRMED_T_DATES = ("2026-11-07", "2026-11-08")
EXPECTED_T_VOLUME = {"2026-11-07": 1517296, "2026-11-08": 774321}
T_WEEKEND_SOURCE = {
    "id": "iss-t-2026-11-weekend",
    "title": "Дневные свечи T за 7–8 ноября в ISS Мосбиржи",
    "url": "https://iss.moex.com/iss/engines/stock/markets/shares/securities/T/candles.json?interval=24&from=2026-11-07&till=2026-11-08&iss.meta=off",
    "checked_on": "2026-12-20",
}


def known_gap_notes(symbol: str, frame: pd.DataFrame, path: Path) -> list[str]:
    if symbol.upper() != "T" or frame is None or frame.empty:
        return []
    first = pd.Timestamp(frame.index[0]).date().isoformat()
    last = pd.Timestamp(frame.index[-1]).date().isoformat()
    covered = [day for day in CONFIRMED_T_DATES if first <= day <= last]
    if not covered:
        return []
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        try:
            rows = conn.execute(
                "SELECT timeframe, substr(ts, 1, 10), count(*), sum(volume) FROM candles "
                "WHERE timeframe IN ('D', '1H') AND ts >= ? AND ts < ? "
                "GROUP BY timeframe, substr(ts, 1, 10)",
                ("2026-11-07", "2026-11-09"),
            ).fetchall()
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return ["Не удалось проверить известный пропуск данных T за 7–8 ноября 2026 года."]
    present = {(tf, day): (count, volume) for tf, day, count, volume in rows}
    def incomplete(day: str, tf: str) -> bool:
        count, volume = present.get((tf, day), (0, None))
        expected_count = 1 if tf == "D" else 10
        return (count != expected_count or volume is None or
                not math.isclose(float(volume), EXPECTED_T_VOLUME[day], rel_tol=0, abs_tol=1e-6))
    missing = [day for day in covered if any(incomplete(day, tf) for tf in ("D", "1H"))]
    if not missing:
        return []
    dates = ", ".join(f"{day[8:10]}.{day[5:7]}.{day[:4]}" for day in missing)
    return [f"Проверка качества на 20.12.2026: за {dates} дневные и/или часовые свечи T "
            "в текущей базе отсутствуют или расходятся с ISS по количеству и объёму. Разметка может быть неполной; "
            "исправленный снимок готовится отдельно от работающих исследований."]
