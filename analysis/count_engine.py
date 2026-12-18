"""Сборка гипотез импульса: свинги, ранжирование, primary и alternate."""
from __future__ import annotations

import pandas as pd

import time

from analysis.impulse_te import search_impulses, select_hypotheses
from analysis.indicators import calc_atr
from analysis.models import WaveCount
from analysis.swing_detector import find_swings
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK, RULES_VERSION


def analyze(
    df: pd.DataFrame,
    *,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    lookback: int = LOOKBACK,
) -> list[WaveCount]:
    """Один расчёт на закрытом ряде. Будущие бары в df передавать нельзя."""
    if df is None or len(df) == 0:
        return [_unlabeled(symbol, timeframe, degree, "insufficient_bars")]
    frame = df.reset_index(drop=True)
    atr_series = calc_atr(frame, ATR_PERIOD)
    atr = float(atr_series.iloc[-1]) if len(atr_series) and pd.notna(atr_series.iloc[-1]) else None
    coarse = find_swings(frame, lookback=lookback, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    fine = find_swings(frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    report: dict = {}
    started = time.perf_counter()
    found = search_impulses(
        coarse,
        frame,
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        fine_swings=fine,
        atr=atr,
        report=report,
    )
    report["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    chosen = select_hypotheses(found)
    LAST_SEARCH.clear()
    LAST_SEARCH.update(report)
    if not chosen:
        unlabeled = _unlabeled(symbol, timeframe, degree, "ok")
        unlabeled.position_evidence.append(str(report.get("outcome", "no_valid_model")))
        return [unlabeled]
    return chosen


LAST_SEARCH: dict = {}


def _unlabeled(symbol: str, timeframe: str, degree: str, quality: str) -> WaveCount:
    return WaveCount(
        symbol=symbol,
        timeframe=timeframe,
        degree=degree,
        pattern="impulse",
        status="unlabeled",
        direction="UP",
        role="primary",
        data_quality=quality,
        rules_version=RULES_VERSION,
        current_wave="unknown",
        current_wave_status="developing",
        position_evidence=["нет допустимого счёта TE"],
    )
