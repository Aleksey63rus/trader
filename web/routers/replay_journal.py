"""Сохранение реконструкции, записи в текущий момент и отдельной заметки."""
from __future__ import annotations

import sqlite3
import os
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from analysis.market_periods import WEEK_POLICY
from config import RULES_VERSION
from scenario_journal.fingerprint import STARTUP_FINGERPRINT, panel_fingerprint, runtime_fingerprint
from scenario_journal.store import append_entry, list_entries
from web.routers.scenario_history import LIVE_SYMBOLS, live_scenario_history

ROOT = Path(__file__).resolve().parents[2]
JOURNAL_PATH = ROOT / "data" / "journals" / "scenario_replay_v1.sqlite"
router = APIRouter()


def journal_path() -> Path:
    override = os.getenv("INVESTOR_JOURNAL_PATH", "").strip()
    return Path(override) if override else JOURNAL_PATH


class SaveEntry(BaseModel):
    kind: Literal["reconstruction", "captured_now", "note"]
    symbol: str = Field(min_length=1, max_length=16)
    as_of: date
    daily_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    code_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    panel_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    note: str = Field(default="", max_length=2000)


def _code_checked(expected: str) -> None:
    if expected != STARTUP_FINGERPRINT or runtime_fingerprint() != STARTUP_FINGERPRINT:
        raise HTTPException(409, "Версия программы изменилась. Перезапустите приложение и заново откройте расчёт.")


@router.get("/api/replay-journal")
def get_entries(symbol: str, limit: int = Query(default=50, ge=1, le=100)):
    code = symbol.upper()
    if code not in LIVE_SYMBOLS:
        from analysis.contour import FROZEN_DETAIL, is_frozen
        raise HTTPException(404, FROZEN_DETAIL if is_frozen(code) else "Инструмент отсутствует в рабочем списке.")
    try:
        return {"symbol": code, "entries": list_entries(journal_path(), code, limit)}
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        raise HTTPException(503, "Не удалось проверить локальный журнал.") from exc


@router.post("/api/replay-journal")
async def save_entry(request: SaveEntry):
    code = request.symbol.upper()
    if code not in LIVE_SYMBOLS:
        from analysis.contour import FROZEN_DETAIL, is_frozen
        raise HTTPException(404, FROZEN_DETAIL if is_frozen(code) else "Инструмент отсутствует в рабочем списке.")
    note = request.note.strip()
    if request.kind == "note" and not note:
        raise HTTPException(400, "Введите текст заметки.")
    _code_checked(request.code_sha256)
    latest = await live_scenario_history(code, as_of=request.as_of.isoformat())
    panel = latest["scenario_panel"]
    if panel.get("daily_data_sha256") != request.daily_sha256:
        raise HTTPException(409, "Данные изменились. Заново откройте выбранную дату перед сохранением.")
    if panel_fingerprint(panel, latest.get("quality_notes")) != request.panel_sha256:
        raise HTTPException(409, "Панель сценариев изменилась. Заново откройте выбранную дату перед сохранением.")
    if request.kind == "captured_now" and panel.get("asOf") != latest.get("last"):
        raise HTTPException(409, "Текущую запись можно сохранить только по последней доступной свече.")
    _code_checked(request.code_sha256)
    content = {"rules_version": RULES_VERSION, "week_policy": WEEK_POLICY,
               "panel_sha256": request.panel_sha256, "data_quality_notes": latest.get("quality_notes") or []}
    if request.kind == "note":
        content["text"] = note
    else:
        content["panel"] = panel
    try:
        return append_entry(journal_path(), kind=request.kind, symbol=code,
                            as_of=request.as_of.isoformat(), daily_sha256=request.daily_sha256,
                            code_sha256=request.code_sha256, payload=content)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(503, "Не удалось сохранить запись в отдельный локальный журнал.") from exc
