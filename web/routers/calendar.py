"""Отдельный календарный аудит, не влияющий на расчёт сценариев."""
from datetime import date
from pathlib import Path
import sqlite3

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from analysis.history import market_db_path
from market_sessions.calendar import load_evidence
from market_sessions.history import compare_history
from web.routers.scenario_history import LIVE_SYMBOLS

router = APIRouter()
WEB = Path(__file__).resolve().parents[1]


@router.get("/calendar", include_in_schema=False)
def calendar_page():
    page = (WEB / "templates" / "calendar.html").read_text(encoding="utf-8")
    return HTMLResponse(page.replace("<!--wave-book-->", '<a id="wave-book" href="/waves/SBER">Семь интервалов</a>'))


@router.get("/api/calendar/{symbol}")
def calendar_for_symbol(symbol: str, start: date, end: date):
    code = symbol.upper()
    if code not in LIVE_SYMBOLS:
        from analysis.contour import FROZEN_DETAIL, is_frozen
        raise HTTPException(404, FROZEN_DETAIL if is_frozen(code) else "Инструмент отсутствует в рабочем списке.")
    if start > end or (end - start).days > 365 or end == date.max:
        raise HTTPException(400, "Выберите период не больше 366 календарных дней.")
    try:
        evidence = load_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Не удалось проверить источник расписания.") from exc
    try:
        return compare_history(market_db_path(code), code, start, end, evidence)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Для этого инструмента нет дневной истории.") from exc
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Не удалось прочитать историю или проверить расписание.") from exc
