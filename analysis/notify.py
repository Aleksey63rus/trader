"""Локальная имитация уведомлений. Наружу ничего не отправляется."""
from __future__ import annotations

from datetime import datetime, timezone


class LocalNotifier:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.outbox: list[dict] = []
        self.seen: set[str] = set()

    def compose(self, symbol: str, text: str) -> dict:
        return {
            "symbol": symbol.upper(),
            "text": text,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "channel": "local-mock",
        }

    def send(self, message_id: str, symbol: str, text: str) -> dict:
        if not self.enabled:
            return {"status": "disabled", "message_id": message_id}
        if message_id in self.seen:
            return {"status": "duplicate", "message_id": message_id}
        if not text.strip():
            return {"status": "error", "message_id": message_id, "reason": "Пустое сообщение не записывается."}
        record = self.compose(symbol, text)
        record["message_id"] = message_id
        record["status"] = "stored"
        self.outbox.append(record)
        self.seen.add(message_id)
        return record
