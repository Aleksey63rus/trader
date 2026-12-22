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


def oscillator_confirmation(
    df: pd.DataFrame | None,
    points: list[dict],
    direction: str,
    pattern: str = "impulse",
    clusters: list[dict] | None = None,
) -> float | None:
    """
    Рекомендация, не правило.
    1.0 — пик MACD/AO у конца волны 3, дивергенция 3–5, либо дивергенция A–C / W–Y.
    0.0 — ряд достаточен, но подтверждения нет.
    None — данных мало.
    Если переданы кластеры, дивергенция подтверждает вариант только внутри кластера.
    """
    if df is None or len(points) < 4 or len(df) < 34:
        return None
    macd = macd_line(df["close"])
    ao = awesome_oscillator(df)
    if pattern in {"zigzag", "double_zigzag", "expanded_flat", "running_flat", "regular_flat"}:
        left_end = int(points[1]["idx"])
        right_end = int(points[3]["idx"])
        if right_end >= len(df) or pd.isna(macd.iloc[right_end]) or pd.isna(ao.iloc[right_end]):
            return None
        divergence = (
            _diverges_pair(macd, points, direction, 1, 3)
            or _diverges_pair(ao, points, direction, 1, 3)
        )
        if divergence and clusters is not None:
            divergence = _in_cluster(float(points[3]["price"]), clusters)
        return 1.0 if divergence else 0.0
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
            divergence = _diverges_pair(macd, points, direction, 3, 5) or _diverges_pair(ao, points, direction, 3, 5)
            if divergence and clusters is not None:
                divergence = _in_cluster(float(points[5]["price"]), clusters)
    return 1.0 if peak or divergence else 0.0


def _in_cluster(price: float, clusters: list[dict]) -> bool:
    for cluster in clusters:
        low = cluster.get("low")
        high = cluster.get("high")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low <= price <= high:
            return True
    return False


def _is_peak(series: pd.Series, start: int, end: int, direction: str) -> bool:
    window = series.iloc[start : end + 1].dropna()
    if window.empty or pd.isna(series.iloc[end]):
        return False
    extreme = float(window.max() if direction == "UP" else window.min())
    return abs(float(series.iloc[end]) - extreme) <= 1e-12


def _diverges_pair(series: pd.Series, points: list[dict], direction: str, left: int, right: int) -> bool:
    left_end = int(points[left]["idx"])
    right_end = int(points[right]["idx"])
    if right_end >= len(series) or pd.isna(series.iloc[left_end]) or pd.isna(series.iloc[right_end]):
        return False
    price_left = float(points[left]["price"])
    price_right = float(points[right]["price"])
    value_left = float(series.iloc[left_end])
    value_right = float(series.iloc[right_end])
    if direction == "UP":
        return price_right > price_left and value_right < value_left
    return price_right < price_left and value_right > value_left
