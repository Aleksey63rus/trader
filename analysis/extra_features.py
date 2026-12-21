"""Дополнительные признаки. Они не меняют правила TE, веса и порядок сценариев."""
from __future__ import annotations

import pandas as pd


def gartley_like(frame: pd.DataFrame) -> dict:
    if len(frame) < 5:
        return {"available": False, "reason": "Недостаточно свечей для дополнительной проверки."}
    close = frame["close"]
    window = close.tail(5).tolist()
    rising = window[-1] > window[0]
    return {
        "available": True,
        "name": "дополнительный размах последних пяти закрытий",
        "direction_hint": "рост" if rising else "снижение",
        "used_in_ranking": False,
    }


def price_action_flags(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"available": False, "reason": "Нет свечей."}
    last = frame.iloc[-1]
    body = abs(float(last["close"]) - float(last["open"]))
    span = float(last["high"]) - float(last["low"])
    return {
        "available": True,
        "wide_range": bool(span > 0 and body / span < 0.3),
        "used_in_ranking": False,
    }
