"""Локальный журнал материалов Trader Evolution. Чужие прогнозы не становятся сигналами."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "research" / "te_journal.json"


def load_journal(path: Path = JOURNAL) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def add_entry(entry: dict, path: Path = JOURNAL) -> list[dict]:
    required = ("date", "source", "symbol", "note")
    if any(not str(entry.get(key) or "").strip() for key in required):
        raise ValueError("В журнале нужны дата, источник, инструмент и заметка.")
    rows = load_journal(path)
    rows.append({key: entry.get(key) for key in ("date", "source", "symbol", "note", "invalidation")})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return rows
