"""Подтверждение входа: заходной импульс, перекрытие и фрактал Вильямса.

Заходным бывает волна 1 импульса или волна A зигзага. Импульс волны C
плоскости заходным не является. Сам заходной участок не торгуют.
Фрактал Вильямса — две свечи с каждой стороны, как уже принято в проекте.
Он известен только после правых свечей. Сделки программа не предлагает.
"""
from __future__ import annotations

import pandas as pd

from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint

WILLIAMS_SIDE = 2
ENTRY_PATTERNS = {"impulse", "leading_diagonal", "zigzag"}
FLAT_PATTERNS = {"expanded_flat", "running_flat", "regular_flat"}


def confirmed_fractals(frame: pd.DataFrame | None) -> list[tuple[str, int]]:
    """Фракталы, у которых уже есть обе правые свечи. Последние n баров не входят."""
    if frame is None or len(frame) < WILLIAMS_SIDE * 2 + 1:
        return []
    if "high" not in frame.columns or "low" not in frame.columns:
        return []
    highs = frame["high"].to_numpy()
    lows = frame["low"].to_numpy()
    found: list[tuple[str, int]] = []
    last = len(frame) - 1 - WILLIAMS_SIDE
    for index in range(WILLIAMS_SIDE, last + 1):
        left_high = highs[index - WILLIAMS_SIDE : index]
        right_high = highs[index + 1 : index + WILLIAMS_SIDE + 1]
        left_low = lows[index - WILLIAMS_SIDE : index]
        right_low = lows[index + 1 : index + WILLIAMS_SIDE + 1]
        is_high = highs[index] > left_high.max() and highs[index] > right_high.max()
        is_low = lows[index] < left_low.min() and lows[index] < right_low.min()
        if is_high and is_low:
            continue
        if is_high:
            found.append(("high", index))
        elif is_low:
            found.append(("low", index))
    return found


def latest_confirmed_fractal(frame: pd.DataFrame | None, *, after_idx: int = 0) -> tuple[str, int] | None:
    later = [item for item in confirmed_fractals(frame) if item[1] >= after_idx]
    return later[-1] if later else None


def fractal_confirms(frame: pd.DataFrame | None, count: WaveCount) -> bool:
    if not count.points:
        return False
    after = int(count.points[1]["idx"]) if len(count.points) >= 2 else int(count.points[0]["idx"])
    latest = latest_confirmed_fractal(frame, after_idx=after)
    if latest is None:
        return False
    expected = "low" if str(count.direction).upper() == "UP" else "high"
    return latest[0] == expected


def entry_impulse_present(count: WaveCount) -> bool:
    if count.pattern in FLAT_PATTERNS:
        return False
    if count.pattern not in ENTRY_PATTERNS:
        return False
    return len(count.points) >= 3


def overlap_confirms_correction(
    count: WaveCount,
    fine_swings: list[SwingPoint] | None,
) -> bool | None:
    """True — откат не импульс из-за перекрытия. False — откат сам похож на импульс."""
    if not entry_impulse_present(count) or not fine_swings:
        return None
    left = int(count.points[1]["idx"])
    right = int(count.points[2]["idx"])
    inside = [point for point in fine_swings if left <= int(point.idx) <= right]
    if len(inside) < 6:
        return None
    from analysis.impulse_te import evaluate_impulse

    saw_impulse = False
    for start in range(len(inside) - 5):
        chunk = inside[start : start + 6]
        checked = evaluate_impulse(chunk, chunk, None, developing_tail=False, depth=1)
        if checked is None:
            continue
        overlap = next((item for item in checked.rule_results if item["rule"] == "w4_no_overlap_w1"), None)
        if overlap is not None and overlap["result"] == "FAIL":
            return True
        if checked.status == "complete":
            saw_impulse = True
    if saw_impulse:
        return False
    return None


def confirmation_state(
    count: WaveCount,
    frame: pd.DataFrame | None = None,
    fine_swings: list[SwingPoint] | None = None,
) -> tuple[bool, str]:
    if count.pattern in FLAT_PATTERNS:
        if fractal_confirms(frame, count):
            return True, "фрактал Вильямса подтверждён; импульс волны C плоскости заходным не является"
        return False, "импульс волны C плоскости заходным не является; фрактального подтверждения нет"
    if fractal_confirms(frame, count):
        return True, "подтверждён фрактал Вильямса; сделки программа не предлагает"
    if not entry_impulse_present(count):
        return False, "заходной импульс ещё не завершён коррекцией; сделки программа не предлагает"
    overlap = overlap_confirms_correction(count, fine_swings)
    if overlap is True:
        return True, "заходной импульс и перекрытие предполагаемой волны 4 подтверждают коррекцию; сделки программа не предлагает"
    if overlap is False:
        return False, "откат после заходного импульса сам похож на импульс; подтверждения нет"
    return False, "заходной импульс есть, но подтверждающего перекрытия или фрактала нет; сделки программа не предлагает"
