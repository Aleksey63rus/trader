"""Протокол trend-d-v1. Одно наблюдение — одна закрытая свеча D."""
from __future__ import annotations

from collections import deque
from datetime import date, datetime, timedelta
from decimal import Decimal
from math import isfinite

VERSION = "trend-d-v1"
START = "2026-01-01"
STOCKS = ("SBER", "GAZP")
MODELS = {
    "momentum": dict(name="Инерция цены", warmup=127, params={"lag": 126},
                     entry="Закрытие выше цены 126 наблюдений назад",
                     exit="Изменение цены за 126 наблюдений не положительно"),
    "average": dict(name="Скользящие средние", warmup=200, params={"fast": 50, "slow": 200},
                    entry="SMA50 выше SMA200", exit="SMA50 не выше SMA200"),
    "channel": dict(name="Канал Дончиана", warmup=21, params={"high": 20, "low": 10},
                    entry="Закрытие выше максимума 20 предыдущих свечей",
                    exit="Закрытие ниже минимума 10 предыдущих свечей"),
}
STATES = {"enter": "Вход", "hold": "Держать", "exit": "Выход", "flat": "Вне позиции", "unknown": "Недостаточно данных"}
DIRECTIONS = {"enter": "long", "hold": "hold", "exit": "exit", "flat": "observe", "unknown": "observe"}


def boundary(day: str, offset=1) -> str:
    return (datetime.fromisoformat(day) + timedelta(days=offset)).isoformat()


def problem(row):
    if not row:
        return "Нет дневной свечи"
    prices = [row.get(k) for k in ("open", "high", "low", "close")]
    if not row.get("valid") or any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in prices):
        return "Недостоверные цены"
    op, high, low, close = prices
    if not low <= min(op, close) <= max(op, close) <= high:
        return "Нарушены границы OHLC"
    if row.get("conflict") or not row.get("sessions"):
        return "Сессия не подтверждена"
    if not row.get("source") or row["source"].startswith("built"):
        return "Исходная свеча не подтверждена"
    return None


def fmt(value):
    return format(value.normalize(), "f").replace(".", ",")


def _condition(code, window, active):
    close = window[-1][0]
    if code == "momentum":
        ref = window[-127][0]
        pct = (close / ref - 1) * 100
        change = f"{pct:+.3f}".replace(".", ",")
        return (close > ref, {"reference": float(ref), "percent": float(pct)},
                f"За 126 наблюдений {fmt(ref)} → {fmt(close)}. Изменение {change} %")
    if code == "average":
        fast = sum(c for c, _, _ in window[-50:]) / 50
        slow = sum(c for c, _, _ in window[-200:]) / 200
        relation = "выше" if fast > slow else "ниже" if fast < slow else "равна"
        return (fast > slow, {"sma50": float(fast), "sma200": float(slow)},
                f"SMA50 {fmt(fast)} {relation} SMA200 {fmt(slow)}")
    upper = max(h for _, h, _ in window[-21:-1])
    lower = min(l for _, _, l in window[-11:-1])
    if close > upper:
        target, why = True, "выше верхней границы"
    elif close < lower:
        target, why = False, "ниже нижней границы"
    else:
        target, why = active, "на границе или внутри канала"
    return (target, {"high20": float(upper), "low10": float(lower)},
            f"Закрытие {fmt(close)} {why}. Верх 20 — {fmt(upper)}, низ 10 — {fmt(lower)}")


def combine(models):
    ready = [v for v in models.values() if v["active"] is not None]
    positive = sum(v["active"] for v in ready)
    if len(ready) < len(MODELS):
        status, why = "incomplete", f"Готовы {len(ready)} из 3. Сравнение пока неполное"
    elif positive == 3:
        status, why = "aligned", "Три активных состояния относятся к одной трендовой группе"
    elif positive == 0:
        status, why = "inactive", "Все три модели вне позиции"
    else:
        status, why = "conflict", f"Активных моделей — {positive} из 3. Общего решения нет"
    return dict(status=status, explanation=why, active=positive, ready=len(ready),
                entries=sum(v["state"] == "enter" for v in ready),
                family="trend", groups=int(positive > 0))


def timeline(rows, absences=(), *, through=None):
    """Передаётся закрытый префикс М1. Ни длина будущего, ни поздние цены не участвуют."""
    daily, duplicates = {}, set()
    last = ""
    for row in rows:
        day = row["date"]
        if day < START or (through and day > through):
            continue
        date.fromisoformat(day)
        if day < last:
            raise ValueError("Нарушен хронологический порядок дневных свечей")
        if day == last:
            duplicates.add(day)
        daily[day] = row
        last = day
    for absence in absences:
        day = absence["date"]
        if START <= day and (not through or day <= through) and absence["reason"] in {"missing", "market_only"}:
            if day in daily:
                duplicates.add(day)
            daily[day] = None

    clean, since = deque(maxlen=200), {}
    result = []
    for day in sorted(daily):
        row = daily[day]
        error = "Дублирование даты" if day in duplicates else problem(row)
        gap = bool(row and row.get("gap_before"))
        if error or gap:
            clean.clear()
            since.clear()
        if not error:
            clean.append(tuple(Decimal(str(row[k])) for k in ("close", "high", "low")))
        window = list(clean)
        states = {}
        for code, rule in MODELS.items():
            if len(window) < rule["warmup"]:
                why = error or ("После пропуска. " if gap else "") + f"Прогрев {len(window)} из {rule['warmup']}"
                states[code] = dict(state="unknown", active=None, reason=why, features={},
                                    since=None, entry_expires=None)
                continue
            previous = since.get(code)
            active, features, why = _condition(code, window, previous is not None)
            if active:
                state = "hold" if previous else "enter"
                since.setdefault(code, day)
            else:
                state = "exit" if previous else "flat"
                since.pop(code, None)
            start = since.get(code) or previous
            states[code] = dict(state=state, active=active, reason=why, features=features,
                                since=start, entry_expires=boundary(start, 2) if start else None)
        result.append(dict(day=day, closed_at=boundary(day), valid_until=boundary(day, 2),
                           close=row["close"] if not error else None, trade_day=row.get("trade_day") if row else None,
                           error=error, gap=gap, models=states, group=combine(states)))
    return result
