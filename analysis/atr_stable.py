"""Устойчивый ATR для экранного зигзага. Рабочий ATR движка не меняется."""
from __future__ import annotations

from typing import Literal

import pandas as pd

from analysis.swing_detector import SwingPoint, _find_local_extrema
from config import ATR_MULTIPLIER, ATR_PERIOD, LOOKBACK


def calc_atr_stable(df: pd.DataFrame, period: int = 14, cap_mult: float = 3.0) -> pd.Series:
    """Одна резкая свеча не поднимает порог выше кратности недавней медианы диапазона."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    median = true_range.rolling(period, min_periods=period).median()
    capped = true_range.where(median.isna() | (true_range <= cap_mult * median), cap_mult * median)
    atr = capped.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    atr.name = "atr"
    return atr


def find_swings_stable(
    df: pd.DataFrame,
    lookback: int = LOOKBACK,
    atr_period: int = ATR_PERIOD,
    atr_multiplier: float = ATR_MULTIPLIER,
) -> list[SwingPoint]:
    """Тот же поиск свингов, фильтр смотрит на устойчивый ATR."""
    source = df if "datetime" in df.columns else df.reset_index(names="datetime")
    frame = source.reset_index(drop=True)
    atr = calc_atr_stable(frame, atr_period)
    highs = _find_local_extrema(frame["high"], lookback, is_high=True)
    lows = _find_local_extrema(frame["low"], lookback, is_high=False)

    def point(index: int, kind: Literal["HIGH", "LOW"]) -> SwingPoint:
        column = "high" if kind == "HIGH" else "low"
        stamp = frame["datetime"].iloc[index] if "datetime" in frame.columns else index
        return SwingPoint(
            idx=index,
            timestamp=stamp,
            price=float(frame[column].iloc[index]),
            kind=kind,
            confirmed_idx=index + lookback,
        )

    candidates = [point(index, "HIGH") for index in highs] + [point(index, "LOW") for index in lows]
    candidates.sort(key=lambda item: item.idx)
    swings: list[SwingPoint] = []
    for item in candidates:
        if not swings:
            swings.append(item)
            continue
        last = swings[-1]
        if item.kind == last.kind:
            if item.kind == "HIGH" and item.price > last.price:
                swings[-1] = item
            elif item.kind == "LOW" and item.price < last.price:
                swings[-1] = item
            continue
        atr_at = atr.iloc[item.confirmed_idx] if item.confirmed_idx < len(atr) else float("nan")
        swing_range = abs(item.price - last.price)
        if pd.notna(atr_at) and float(atr_at) > 0 and swing_range < atr_multiplier * float(atr_at):
            continue
        swings.append(item)
    return swings
