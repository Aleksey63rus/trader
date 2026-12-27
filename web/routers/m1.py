"""Просмотр только уже зафиксированных копий М1. Открытие не запускает загрузку ISS."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader

from market_data.report import compact
from market_data.snapshots import HOME, SYMBOLS, digest, local, now
from market_data.view import view_at

router = APIRouter(tags=["market-data"])
templates = Environment(loader=FileSystemLoader(Path(__file__).resolve().parents[1] / "templates"), autoescape=True)
templates.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "allow_nan": False, "separators": (",", ":")}


def home():
    return Path(os.environ.get("INVESTOR_M1_HOME") or HOME)


def render(report, offline=False):
    return templates.get_template("m1.html").render(report=report, offline=offline)


@router.get("/m1", response_class=HTMLResponse)
def page():
    try:
        key = (home() / "latest").read_text(encoding="ascii")
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError
        data = json.loads((home() / "reports" / key / "report.json").read_bytes())
        if digest(data) != key:
            raise ValueError
        return HTMLResponse(render(data), headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404, "Сначала подготовьте локальную ведомость М1") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Не удалось подтвердить версию отчёта") from exc


@router.get("/api/m1/{symbol}")
def as_of(symbol: str, at: str, reconstruct: bool = False):
    symbol = symbol.upper()
    if symbol not in SYMBOLS:
        raise HTTPException(404, "Инструмент вне М1")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?", at):
        raise HTTPException(422, "Нужны дата и время по Москве")
    try:
        stamp = local(at)
        if stamp > now():
            raise ValueError
    except ValueError as exc:
        raise HTTPException(422, "Укажите прошедшее московское время") from exc
    try:
        book = view_at(home(), stamp, reconstruct=reconstruct)
        return compact(book, symbol)
    except LookupError as exc:
        raise HTTPException(409, "На этот момент нет фактического снимка. Можно выбрать реконструкцию.") from exc
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise HTTPException(503, "Проверка источника или версии не пройдена") from exc
