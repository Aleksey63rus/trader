"""Видимый счёт импульса по уже подтверждённым свингам текущего интервала.

Автор считает только ощутимые волны и не задаёт отдельный порог размера.
Программа берёт подтверждённые свинги того же поиска и не вводит новый отсев.
Завершённый импульс даёт 5, 9, 13 или 17 волн. Одна направленная палка тоже
считается завершённым импульсом и не дробится.
"""
from __future__ import annotations

from analysis.swing_detector import SwingPoint

FINISHED_VISIBLE = frozenset({1, 5, 9, 13, 17})


def visible_wave_count(points: list[SwingPoint], swings: list[SwingPoint] | None) -> int | None:
    if len(points) < 2:
        return None
    start = int(points[0].idx)
    end = int(points[-1].idx)
    if end < start:
        start, end = end, start
    by_idx: dict[int, SwingPoint] = {}
    for point in list(swings or []) + list(points):
        idx = int(point.idx)
        if start <= idx <= end:
            by_idx[idx] = point
    if len(by_idx) < 2:
        return None
    return len(by_idx) - 1
