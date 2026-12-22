"""Отдельная предварительная разметка около последнего подтверждённого свинга.

Она не меняет основной выбор, сценарные карточки или исторические исследования.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Integral

import pandas as pd

from analysis.count_engine import _refresh_structure
from analysis.impulse_te import rank_counts
from analysis.indicators import calc_atr
from analysis.models import WaveCount
from analysis.swing_detector import find_swings
from analysis.te_checklist import apply_checklist
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK

RECENT_POLICY = "recent-confirmed-swing-v1"
# Вычислительный предел проверки, не срок волны и не правило Эллиотта.
RECENT_INSPECT_CAP = 12
_BLOCKED = {"complex_zigzag", "combination_candidate"}


def _valid_points(count: WaveCount, history: pd.DataFrame) -> bool:
    """Не принимаем неподтверждённые или не принадлежащие срезу точки."""
    previous = -1
    for point in count.points:
        if not isinstance(point, dict):
            return False
        index = point.get("idx")
        confirmed = point.get("confirmed_idx")
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or isinstance(confirmed, bool) or not isinstance(confirmed, Integral)):
            return False
        if not (previous < index <= confirmed < len(history)):
            return False
        try:
            if pd.Timestamp(point.get("timestamp")) != pd.Timestamp(history.index[index]):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        previous = index
    return True


def analyze_recent_wave(history: pd.DataFrame, found: list[WaveCount], *, inspect_cap: int = RECENT_INSPECT_CAP) -> dict:
    """Ищет один пример среди вариантов с последней подтверждённой опорной точкой.

    Все бары должны уже относиться к разрешённому закрытому срезу. Не строит
    свечи по календарю и не использует будущие данные. Одно совпадение не
    означает, что вариант лучше других или пригоден для прогноза.
    """
    result = {"policy": RECENT_POLICY, "state": "no_data", "latest_swing": None, "ambiguous_swing": None,
              "last_bar": None, "candidate": None, "eligible": 0, "inspected": 0,
              "inspect_cap": max(0, int(inspect_cap))}
    if history is None or history.empty:
        return result
    frame = history.reset_index(names="datetime")
    coarse = find_swings(frame, lookback=LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    result["last_bar"] = str(history.index[-1])
    if not coarse:
        result["state"] = "no_confirmed_swing"
        return result
    latest = coarse[-1]
    if latest.confirmed_idx is None or latest.confirmed_idx >= len(history):
        result["state"] = "no_confirmed_swing"
        return result
    confirmation = None
    if "confirmed_at" in history:
        stamp = history["confirmed_at"].iloc[latest.confirmed_idx]
        if pd.notna(stamp):
            confirmation = str(pd.Timestamp(stamp))
    if len(coarse) > 1 and coarse[-2].idx == latest.idx and coarse[-2].kind != latest.kind:
        # По OHLC одной свечи неизвестно, какой из её экстремумов возник первым.
        pair = {point.kind: float(point.price) for point in coarse[-2:]}
        result["ambiguous_swing"] = {"extremum_at": str(latest.timestamp), "earliest_confirmation_at": confirmation,
                                     "high": pair["HIGH"], "low": pair["LOW"]}
        result["state"] = "ambiguous_swing"
        return result
    result["latest_swing"] = {"extremum_at": str(latest.timestamp), "earliest_confirmation_at": confirmation,
                              "kind": latest.kind, "price": float(latest.price)}
    price = float(frame["close"].iloc[-1])
    ordered = rank_counts(found or [], last_price=price)
    eligible = []
    for count in ordered:
        if (count.status != "developing" or count.pattern in _BLOCKED or count.overlap_exception
                or len(count.points) < 3):
            continue
        end = count.points[-1]
        if (isinstance(end, dict) and end.get("idx") == latest.idx and end.get("confirmed_idx") == latest.confirmed_idx
                and end.get("kind") == latest.kind
                and end.get("price") == latest.price and _valid_points(count, history)):
            eligible.append(count)
    result["eligible"] = len(eligible)
    if not eligible:
        result["state"] = "no_candidate"
        return result
    atr_values = calc_atr(frame, ATR_PERIOD)
    atr = float(atr_values.iloc[-1]) if len(atr_values) and pd.notna(atr_values.iloc[-1]) else None
    fine = find_swings(frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    for item in eligible[:result["inspect_cap"]]:
        count = deepcopy(item)
        result["inspected"] += 1
        _refresh_structure(count, fine, frame, atr)
        apply_checklist(count)
        verdicts = [rule.get("result") for rule in count.rule_results]
        # Одна только UNKNOWN-геометрия не является проверенным признаком модели.
        if (count.status == "developing" and count.checklist_verdict != "fail"
                and not count.overlap_exception and "FAIL" not in verdicts and "PASS" in verdicts):
            count.role = "recent"
            result["candidate"] = count
            result["state"] = "available"
            return result
    result["state"] = "limit" if len(eligible) > result["inspected"] else "no_candidate"
    return result
