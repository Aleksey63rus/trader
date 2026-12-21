"""Обзор дневных счетов по локальному списку инструментов."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from analysis.chart_history import load_chart_frame
from analysis.chart_review import degree_ru
from analysis.data_fingerprint import data_slice_id
from analysis.labels_ru import direction_ru, instrument_name, pattern_ru, status_ru
from config import RULES_VERSION
from web.routers.charts import (
    _ANALYSIS_CODE_FINGERPRINT,
    _analysis_view_id,
    _four_hour_context,
    _nest_4h,
    _primary,
    analyze_history,
)

router = APIRouter(tags=["scan"])
TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "templates")
TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)
_SCAN_CACHE: dict[str, dict] = {}
_SCAN_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "scan_v1"


def _scan_path(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return _SCAN_DIR / f"{digest}.json"


def _scan_disk_enabled() -> bool:
    return "pytest" not in sys.modules


def _load_scan(key: str) -> dict | None:
    cached = _SCAN_CACHE.get(key)
    if cached is not None:
        return cached
    if not _scan_disk_enabled():
        return None
    path = _scan_path(key)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("symbol") not in TICKERS:
        return None
    _SCAN_CACHE[key] = payload
    return payload


def _save_scan(key: str, payload: dict) -> None:
    _SCAN_CACHE[key] = payload
    if not _scan_disk_enabled():
        return
    try:
        _SCAN_DIR.mkdir(parents=True, exist_ok=True)
        path = _scan_path(key)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        return


def build_scan_payload(code: str, nest: int = 0) -> dict:
    daily = load_chart_frame(code, "D")
    hourly = _four_hour_context(code, daily) if nest == 1 else None
    hourly_key = (_analysis_view_id(code, "4H", hourly) if hourly is not None and not hourly.empty else "no-4h")
    key = (
        f"{code}:{int(nest)}:{data_slice_id(daily)}:{daily.index[-1]}:{RULES_VERSION}:"
        f"{hourly_key}:{_ANALYSIS_CODE_FINGERPRINT}"
    )
    cached = _load_scan(key)
    if cached is not None:
        return cached
    counts, _higher = analyze_history(code, daily, "D")
    primary = _primary(counts)
    end = str(daily.index[-1].date())
    payload = {
        "symbol": code,
        "name": instrument_name(code),
        "end": end,
        "pattern": None if primary is None else pattern_ru(primary.pattern),
        "direction": None if primary is None else direction_ru(primary.direction),
        "degree": None if primary is None else degree_ru(primary.degree),
        "wave": None if primary is None else primary.current_wave,
        "status": None if primary is None else status_ru(primary.status),
        "chart": f"/chart/{code}/view?tf=D&period=1y&as_of={end}",
        "chart_4h": f"/chart/{code}/view?tf=4H&period=1m&as_of={end}",
        "nest_4h": "",
    }
    if nest == 1:
        payload["nest_4h"] = _nest_4h(code, daily, primary, hourly=hourly)
        latest_hourly = _four_hour_context(code, daily)
        latest_key = (_analysis_view_id(code, "4H", latest_hourly)
                      if latest_hourly is not None and not latest_hourly.empty else "no-4h")
        if latest_key == hourly_key:
            _save_scan(key, payload)
    else:
        _save_scan(key, payload)
    return payload


def warm_daily_scan(symbol: str) -> None:
    build_scan_payload(symbol, 0)


@router.get("/scan", response_class=HTMLResponse)
async def scan_view(request: Request):
    return TEMPLATES.TemplateResponse(request, "scan.html", {"tickers": TICKERS})


@router.get("/api/scan/{symbol}")
async def scan_symbol(symbol: str, nest: int = 0) -> JSONResponse:
    code = symbol.upper()
    if code not in TICKERS:
        raise HTTPException(status_code=404, detail="Этого инструмента нет в рабочем списке.")
    try:
        payload = await asyncio.to_thread(build_scan_payload, code, nest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Для этого инструмента нет сохранённой истории.") from exc
    return JSONResponse(content=payload)
