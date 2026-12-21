"""Повторное использование автоматически сохранённой реконструкции префикса."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Callable

from analysis.data_fingerprint import data_slice_id
from analysis.market_periods import WEEK_POLICY
from config import RULES_VERSION
from scenario_journal.fingerprint import STARTUP_FINGERPRINT, panel_fingerprint, runtime_fingerprint
from scenario_journal.store import append_automatic_once, find_automatic

ROOT = Path(__file__).resolve().parents[1]


def journal_path() -> Path:
    override = os.getenv("INVESTOR_JOURNAL_PATH", "").strip()
    return Path(override) if override else ROOT / "data" / "journals" / "scenario_replay_v1.sqlite"


def get_reconstruction(symbol: str, frame, quality_notes: list[str], build: Callable[[], dict]) -> tuple[dict, dict]:
    """Не выдаёт реконструкцию за прогноз, сохранённый в прошлом."""
    code = symbol.upper()
    as_of = str(frame.index[-1])[:10]
    digest = data_slice_id(frame)
    try:
        if runtime_fingerprint() != STARTUP_FINGERPRINT:
            return build(), {"status": "code_changed"}
        entry = find_automatic(journal_path(), symbol=code, as_of=as_of, daily_sha256=digest,
                               code_sha256=STARTUP_FINGERPRINT, quality_notes=quality_notes)
        if entry is not None:
            return entry["payload"]["panel"], {"status": "reused", "saved_at": entry["saved_at"]}
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
        return build(), {"status": "unavailable"}

    panel = build()
    try:
        if runtime_fingerprint() != STARTUP_FINGERPRINT:
            return panel, {"status": "code_changed"}
        payload = {"automatic": True, "rules_version": RULES_VERSION, "week_policy": WEEK_POLICY,
                   "panel_sha256": panel_fingerprint(panel, quality_notes),
                   "data_quality_notes": quality_notes, "panel": panel}
        entry, created = append_automatic_once(
            journal_path(), symbol=code, as_of=as_of, daily_sha256=digest,
            code_sha256=STARTUP_FINGERPRINT, payload=payload,
        )
        return entry["payload"]["panel"], {"status": "saved" if created else "reused", "saved_at": entry["saved_at"]}
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
        return panel, {"status": "unavailable"}
