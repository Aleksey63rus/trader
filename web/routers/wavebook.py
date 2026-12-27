"""Рабочий экран семи интервалов. Источник архива только серверный."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
import os
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from jinja2 import Environment, FileSystemLoader

from analysis.derived_periods import source_token
from analysis.history import market_db_path
from analysis.market_periods import moscow_now
from analysis.wavebook import ledger
from analysis.wavebook.logic import FRAMES, digest
from web.routers.charts import _require_working_symbol
from web.wave_book import REVISION, collect

router = APIRouter(tags=["waves"])
_TEMPLATES = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / "templates"),
                         autoescape=True)
_TEMPLATES.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "allow_nan": False, "separators": (",", ":")}
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wavebook")
_lock = Lock()
_jobs = OrderedDict()


def db():
    return Path(os.environ.get("INVESTOR_WAVEBOOK_PATH") or ledger.DEFAULT_PATH)


def render(symbol, books=None):
    return _TEMPLATES.get_template("wavebook.html").render(initial={"symbol": symbol, "books": books or []})


@router.get("/waves/{symbol}", response_class=HTMLResponse)
def page(symbol: str):
    return HTMLResponse(render(_require_working_symbol(symbol)), headers={"Cache-Control": "no-store"})


def response(value, status=200):
    return JSONResponse(value, status_code=status, headers={"Cache-Control": "no-store"})


@router.get("/api/waves/{symbol}/archive")
def archive(symbol: str, seq: Annotated[int | None, Query(ge=1, le=9223372036854775807)] = None):
    ticker = _require_working_symbol(symbol)
    try:
        if seq is not None:
            return response(ledger.get(db(), ticker, seq))
        return response(ledger.entries(db(), ticker))
    except KeyError as exc:
        raise HTTPException(404, "Запись не найдена для этого инструмента") from exc
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise HTTPException(503, "Не удалось прочитать или подтвердить журнал") from exc


def _run(path, symbol, day, state):
    def progress(tf, _elapsed):
        state["finished"] = FRAMES.index(tf)+1
    book, frames = collect(symbol, day, progress)
    return ledger.record(path, book, frames)["seq"]


@router.post("/api/waves/{symbol}")
def analyze(symbol: str, as_of: Annotated[str | None, Query(
    pattern=r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?$"
)] = None):
    ticker = _require_working_symbol(symbol)
    try:
        at = datetime.fromisoformat(as_of) if as_of else None
    except ValueError as exc:
        raise HTTPException(400, "Неверная дата расчёта") from exc
    if at is not None and at.date() >= moscow_now().date():
        raise HTTPException(400, "Для воспроизведения выберите прошедший день")
    day = at.isoformat() if at and len(as_of) > 10 else as_of
    try:
        path = db()
        token = source_token(market_db_path(ticker))
        key = digest([str(path), ticker, day, REVISION, token, None if day else str(moscow_now().floor("h"))])
        with _lock:
            if key not in _jobs:
                for k in list(_jobs):
                    if len(_jobs) < 24:
                        break
                    if _jobs[k][1].done():
                        del _jobs[k]
                if len(_jobs) >= 24:
                    raise HTTPException(429, "Дождитесь завершения текущих расчётов")
                state = {"finished": 0}
                _jobs[key] = (state, _executor.submit(_run, path, ticker, day, state))
            state, task = _jobs[key]
            _jobs.move_to_end(key)
        if not task.done():
            return response({"symbol": ticker, "day": day, "finished": state["finished"], "total": len(FRAMES)}, 202)
        try:
            book = ledger.get(path, ticker, task.result())
        except Exception:
            with _lock:
                if _jobs.get(key, (None, None))[1] is task:
                    del _jobs[key]
            raise
        if source_token(market_db_path(ticker)) != token or book["day"] != day or book["revision"] != REVISION:
            raise HTTPException(409, "Срез изменился. Обновите расчёт.")
        return response(book)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        logging.getLogger(__name__).exception("wavebook: %s", ticker)
        raise HTTPException(503, "Не удалось собрать семь интервалов. Доступны прежние записи журнала.") from exc
