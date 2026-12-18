"""Проверка ряда и ожидаемые границы тикеров. Живые границы важнее таблицы."""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TickerBound:
    ticker: str
    expected_end: str | None = None
    expected_start: str | None = None
    note: str = ""


# Исторические факты, сверенные с ISS 19.12.2026. Текущий конец ряда сюда не входит.
TICKER_BOUNDS: tuple[TickerBound, ...] = (
    TickerBound("YNDX", expected_end="2024-06-14", note="ряд обрывается, YDEX не склеивать"),
    TickerBound("YDEX", expected_start="2024-07-24", note="лот 1, между YNDX и YDEX есть перерыв"),
    TickerBound("TCSG", expected_end="2024-11-27", note="далее код T"),
    TickerBound("T", expected_start="2019-10-28", note="история на ISS уже под новым кодом"),
    TickerBound("FIVE", expected_end="2024-04-03", note="не склеивать с X5"),
    TickerBound("X5", expected_start="2025-01-09", note="это не переименование FIVE"),
)


def validate_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Оставляет годные бары и возвращает предупреждения. Цены не корректирует."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"в ряде нет колонок: {sorted(missing)}")
    warnings: list[str] = []
    prices = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    volume = pd.to_numeric(df["volume"], errors="coerce")
    ok = (
        prices.notna().all(axis=1)
        & prices.map(math.isfinite).all(axis=1)
        & volume.notna()
        & volume.map(math.isfinite)
        & prices["high"].ge(prices["low"])
        & prices["open"].ge(prices["low"])
        & prices["open"].le(prices["high"])
        & prices["close"].ge(prices["low"])
        & prices["close"].le(prices["high"])
        & prices.gt(0).all(axis=1)
        & volume.ge(0)
    )
    dropped = int((~ok).sum())
    if dropped:
        warnings.append(f"отброшено баров с плохим OHLC: {dropped}")
    clean = df.loc[ok].copy()
    if clean.index.has_duplicates:
        warnings.append("удалены дубликаты времени")
        clean = clean[~clean.index.duplicated(keep="last")]
    return clean, warnings


def compare_candle_border(ticker: str, actual_from: str | None, actual_till: str | None) -> list[str]:
    """Фактические границы важнее таблицы. Расхождение — предупреждение, не склейка."""
    bound = next((item for item in TICKER_BOUNDS if item.ticker == ticker), None)
    if bound is None:
        return []
    notes: list[str] = []
    if bound.expected_end and actual_till and actual_till < bound.expected_end:
        notes.append(
            f"WARN {ticker}: candleborders till {actual_till} раньше ожидаемого {bound.expected_end}"
        )
    if bound.expected_start and actual_from and actual_from > bound.expected_start:
        notes.append(
            f"WARN {ticker}: candleborders from {actual_from} позже ожидаемого {bound.expected_start}"
        )
    return notes
