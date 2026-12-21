"""Финансовый бэктест на локальной истории. Аналитические исходы E не меняет."""
from __future__ import annotations

from math import isfinite

from analysis.paper import PaperBroker

COMMISSION = 0.0005
SLIPPAGE = 0.0002


def _hit_target(direction: str, high: float, low: float, target: float) -> bool:
    return high >= target if direction == "up" else low <= target


def _hit_cancel(direction: str, high: float, low: float, cancel: float, boundary: str) -> bool:
    if direction == "up":
        return low <= cancel if boundary == "touch" else low < cancel
    return high >= cancel if boundary == "touch" else high > cancel


def simulate_scenario(frame, issue: dict, *, lot: int = 1, broker: PaperBroker | None = None) -> dict:
    """Один сценарий без искусственного срока; данные после среза не додумываются."""
    start = int(issue["formed_idx"])
    if start < 0 or start >= len(frame):
        raise ValueError("Дата выпуска находится за пределами ряда.")
    if start + 1 >= len(frame):
        return {"status": "no_entry", "trades": []}
    direction = str(issue.get("direction") or "").lower()
    if direction not in {"up", "down"}:
        raise ValueError("Неизвестное направление сценария.")
    target = issue.get("target")
    cancel = issue.get("cancel") if issue.get("cancel") is not None else issue.get("invalidation_price")
    if target is None or cancel is None:
        return {"status": "no_levels", "trades": []}
    target, cancel = float(target), float(cancel)
    boundary = str(issue.get("boundary") or "strict")
    close = float(frame["close"].iloc[start])
    if (not all(isfinite(x) and x > 0 for x in (target, cancel, close)) or boundary not in {"strict", "touch"}
            or (direction == "up" and not cancel < close < target)
            or (direction == "down" and not target < close < cancel)):
        raise ValueError("Цель и граница отмены не соответствуют сценарию.")
    entry_idx = start + 1
    entry_open = float(frame["open"].iloc[entry_idx])
    # На открытии цена уже за границей: задним числом войти раньше гэпа нельзя.
    if (_hit_target(direction, entry_open, entry_open, target)
            or _hit_cancel(direction, entry_open, entry_open, cancel, boundary)):
        return {"status": "missed_at_open", "entry_idx": None, "trades": [],
                "note": "На первом доступном открытии цель или отмена уже достигнуты."}
    side_in = "buy" if direction == "up" else "sell"
    side_out = "sell" if direction == "up" else "buy"
    broker = broker or PaperBroker(commission=COMMISSION, slippage=SLIPPAGE)
    if broker.state.position != 0:
        raise ValueError("На paper-счёте уже открыта позиция.")
    before_cash = broker.state.cash
    journal_start = len(broker.state.journal)
    broker.apply(f"{issue.get('episode_id')}-in", side_in, lot, entry_open, "вход после закрытия сигнала")
    for idx in range(entry_idx, len(frame)):
        high = float(frame["high"].iloc[idx])
        low = float(frame["low"].iloc[idx])
        opened = float(frame["open"].iloc[idx])
        # Открытие известно раньше остальных цен свечи. Входная свеча уже проверена выше.
        at_open_target = _hit_target(direction, opened, opened, target)
        at_open_cancel = _hit_cancel(direction, opened, opened, cancel, boundary)
        target_hit = _hit_target(direction, high, low, target)
        cancel_hit = _hit_cancel(direction, high, low, cancel, boundary)
        if target_hit or cancel_hit:
            if at_open_target or at_open_cancel:
                outcome = "target_first" if at_open_target else "invalidated"
                exit_idx = idx
                exit_price = opened
            else:
                outcome = "ambiguous" if target_hit and cancel_hit else "target_first" if target_hit else "invalidated"
                if idx + 1 >= len(frame):
                    return {"status": "incomplete", "entry_idx": entry_idx,
                            "event_idx": idx, "trades": broker.state.journal[journal_start:],
                            "note": "Событие видно по закрытой свече, но следующего открытия ещё нет."}
                exit_idx = idx + 1
                exit_price = float(frame["open"].iloc[idx + 1])
            broker.apply(f"{issue.get('episode_id')}-out", side_out, lot, exit_price, outcome)
            return {"status": outcome, "entry_idx": entry_idx, "event_idx": idx, "exit_idx": exit_idx,
                    "pnl": broker.state.cash - before_cash, "trades": broker.state.journal[journal_start:]}
    return {"status": "pending", "entry_idx": entry_idx, "trades": broker.state.journal[journal_start:],
            "note": "На последней доступной свече позиция ещё открыта; закрытый результат не рассчитан."}


def buy_and_hold(frame, start_idx: int, end_idx: int, *, lot: int = 1) -> dict:
    broker = PaperBroker(commission=COMMISSION, slippage=SLIPPAGE)
    entry = float(frame["open"].iloc[start_idx])
    exit_price = float(frame["open"].iloc[end_idx])
    broker.apply("bh-in", "buy", lot, entry, "базовое удержание")
    broker.apply("bh-out", "sell", lot, exit_price, "базовое удержание")
    return {"pnl": broker.state.cash - 1_000_000.0, "trades": broker.state.journal}
