"""MACD по линии и Awesome Oscillator. Только уже закрытые бары переданного ряда."""
from __future__ import annotations

import pandas as pd


def macd_line(close: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    """Линия MACD: EMA(12) − EMA(26). Гистограмму не используем."""
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    line.name = "macd"
    return line


def awesome_oscillator(df: pd.DataFrame, fast: int = 5, slow: int = 34) -> pd.Series:
    """AO = SMA(median, 5) − SMA(median, 34), median = (high + low) / 2."""
    median = (df["high"] + df["low"]) / 2.0
    line = median.rolling(fast, min_periods=fast).mean() - median.rolling(slow, min_periods=slow).mean()
    line.name = "ao"
    return line


def oscillator_confirmation(df: pd.DataFrame | None, points: list[dict], direction: str) -> float | None:
    """
    Рекомендация, не правило.
    1.0 — пик MACD/AO у конца волны 3 или дивергенция между волнами 3 и 5.
    0.0 — ряд достаточен, но подтверждения нет.
    None — данных мало.
    """
    if df is None or len(points) < 4 or len(df) < 34:
        return None
    macd = macd_line(df["close"])
    ao = awesome_oscillator(df)
    w3_end = int(points[3]["idx"])
    if w3_end >= len(df) or pd.isna(macd.iloc[w3_end]) or pd.isna(ao.iloc[w3_end]):
        return None
    w3_start = int(points[2]["idx"])
    # Пик: значение на ортодоксальном конце волны 3 совпадает с экстремумом индикатора внутри этой волны.
    peak = _is_peak(macd, w3_start, w3_end, direction) or _is_peak(ao, w3_start, w3_end, direction)
    divergence = False
    # Дивергенция только после завершённой волны 5 и только если цена обновила экстремум волны 3.
    if len(points) >= 6:
        w5_end = int(points[5]["idx"])
        if w5_end < len(df):
            divergence = _diverges(macd, points, direction, w3_end, w5_end) or _diverges(ao, points, direction, w3_end, w5_end)
    return 1.0 if peak or divergence else 0.0


def _is_peak(series: pd.Series, start: int, end: int, direction: str) -> bool:
    window = series.iloc[start : end + 1].dropna()
    if window.empty or pd.isna(series.iloc[end]):
        return False
    extreme = float(window.max() if direction == "UP" else window.min())
    return abs(float(series.iloc[end]) - extreme) <= 1e-12


def _diverges(series: pd.Series, points: list[dict], direction: str, w3_end: int, w5_end: int) -> bool:
    if w5_end >= len(series) or pd.isna(series.iloc[w3_end]) or pd.isna(series.iloc[w5_end]):
        return False
    price3 = float(points[3]["price"])
    price5 = float(points[5]["price"])
    value3 = float(series.iloc[w3_end])
    value5 = float(series.iloc[w5_end])
    if direction == "UP":
        return price5 > price3 and value5 < value3
    return price5 < price3 and value5 > value3
