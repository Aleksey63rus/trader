"""Локальный paper-контур. Реальный брокер не вызывается."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class PaperState:
    cash: float
    position: int = 0
    entry: float | None = None
    journal: list[dict] = field(default_factory=list)
    seen: list[str] = field(default_factory=list)


class PaperBroker:
    def __init__(self, cash: float = 1_000_000.0, commission: float = 0.0005, slippage: float = 0.0002) -> None:
        self.commission = commission
        self.slippage = slippage
        self.state = PaperState(cash=cash)

    def apply(self, event_id: str, side: str, quantity: int, price: float, reason: str) -> dict:
        if event_id in self.state.seen:
            return {"status": "duplicate", "event_id": event_id}
        if quantity <= 0 or price <= 0:
            raise ValueError("Количество и цена должны быть положительными.")
        fill = price * (1 + self.slippage) if side == "buy" else price * (1 - self.slippage)
        cost = fill * quantity
        fee = cost * self.commission
        if side == "buy" and self.state.position == 0:
            if cost + fee > self.state.cash:
                raise RuntimeError("Недостаточно средств paper-счёта.")
            self.state.cash -= cost + fee
            self.state.position = quantity
            self.state.entry = fill
        elif side == "sell" and self.state.position == 0:
            self.state.cash += cost - fee
            self.state.position = -quantity
            self.state.entry = fill
        elif side == "sell" and self.state.position == quantity:
            self.state.cash += cost - fee
            self.state.position = 0
            self.state.entry = None
        elif side == "buy" and self.state.position == -quantity:
            if cost + fee > self.state.cash:
                raise RuntimeError("Недостаточно средств paper-счёта.")
            self.state.cash -= cost + fee
            self.state.position = 0
            self.state.entry = None
        else:
            raise RuntimeError("Paper-счёт не открывает вторую позицию и не меняет сторону частично.")
        record = {
            "event_id": event_id,
            "side": side,
            "quantity": quantity,
            "price": fill,
            "fee": fee,
            "reason": reason,
            "cash": self.state.cash,
        }
        self.state.journal.append(record)
        self.state.seen.append(event_id)
        return record

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self.state), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, **kwargs) -> "PaperBroker":
        broker = cls(**kwargs)
        payload = json.loads(path.read_text(encoding="utf-8"))
        broker.state = PaperState(**payload)
        return broker
