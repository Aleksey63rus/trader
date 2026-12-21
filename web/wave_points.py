"""Пояснение времени локальных экстремумов без изменения волновых правил."""
from __future__ import annotations

from numbers import Integral

import pandas as pd


def _position(value, length: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        return None
    index = int(value)
    return index if 0 <= index < length else None


def describe_wave_points(counts, history: pd.DataFrame, timeframe: str) -> list[dict]:
    """Отмечает раннее время по алгоритму, не утверждая факт старого прогноза."""
    result = []
    for count in counts or []:
        points = []
        for point in getattr(count, "points", []) or []:
            position = _position(point.get("idx"), len(history))
            confirmed = _position(point.get("confirmed_idx"), len(history))
            extremum_at = point.get("timestamp")
            confirmation_at = None
            try:
                matches_frame = (position is not None and extremum_at is not None and
                                 pd.Timestamp(extremum_at) == pd.Timestamp(history.index[position]))
            except (TypeError, ValueError):
                matches_frame = False
            if matches_frame and confirmed is not None and confirmed >= position:
                if timeframe in {"D", "W", "M"}:
                    confirmation_at = pd.Timestamp(history.index[confirmed]).normalize() + pd.Timedelta(days=1)
                elif "confirmed_at" in history:
                    candidate = history["confirmed_at"].iloc[confirmed]
                    if pd.notna(candidate):
                        confirmation_at = pd.Timestamp(candidate)
            points.append({"kind": point.get("kind"), "price": point.get("price"),
                           "extremum_at": str(extremum_at) if extremum_at is not None else None,
                           "earliest_confirmation_at": (str(confirmation_at) if confirmation_at is not None else None)})
        if points:
            result.append({"role": getattr(count, "role", ""), "points": points})
    return result
