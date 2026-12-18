"""Чистые функции правил TE. Валидатор модели только вызывает их."""
from __future__ import annotations

import math


def pct_length(p_start: float, p_end: float) -> float | None:
    """Процентная длина. При нечисловой или неположительной базе возвращает None."""
    if not math.isfinite(p_start) or not math.isfinite(p_end) or p_start <= 0:
        return None
    return abs(p_end - p_start) / p_start


def retracement_ratio(
    impulse_start: float,
    impulse_end: float,
    correction_end: float,
) -> float | None:
    """Знаковая доля отката. Положительное значение — ход против импульса."""
    if not all(math.isfinite(v) for v in (impulse_start, impulse_end, correction_end)):
        return None
    span = impulse_end - impulse_start
    if span == 0:
        return None
    return (impulse_end - correction_end) / span


def wave3_not_shortest(
    length_w1: float | None,
    length_w3: float | None,
    length_w5: float | None,
) -> str:
    """PASS / FAIL / UNKNOWN. До завершения волны 5 равенство с волной 1 уже даёт PASS."""
    if length_w1 is None or length_w3 is None:
        return "UNKNOWN"
    if length_w5 is None:
        return "PASS" if length_w3 >= length_w1 else "UNKNOWN"
    return "PASS" if length_w3 >= min(length_w1, length_w5) else "FAIL"


def channel_unavailable(t2: float, t4: float) -> bool:
    return t2 == t4
