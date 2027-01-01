"""
Momentum Filter Trader — FastAPI Web Application v2.0
=====================================================
Routes:
  GET  /                       main dashboard
  POST /api/upload             upload CSV
  GET  /api/download/{ticker}  download fresh data from MOEX ISS
  POST /api/backtest           run backtest (single ticker)
  POST /api/compare            run all 7 schemes on uploaded data
  GET  /api/chart              Plotly JSON chart
  GET  /api/schemes            list of available TP schemes
  GET  /api/status             current app state
  GET  /api/export             download backtest results as CSV
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from plotly.subplots import make_subplots
from pydantic import BaseModel

# ── App setup ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
ROOT_DIR = BASE_DIR.parent

import sys
sys.path.insert(0, str(ROOT_DIR))

from core.data_loader import fetch_moex, load_csv, save_csv
from core.strategy   import SCHEMES, BacktestEngine, BacktestResult
from web.routers.charts import router as chart_router
from web.routers.scan import router as scan_router
from web.routers.scenario_history import router as scenario_history_router
from web.routers.calendar import router as calendar_router
from web.routers.replay_journal import router as replay_journal_router
from web.routers.wavebook import router as wavebook_router
from web.routers.m1 import router as market_data_router
from web.routers.journal import router as journal_router
from web.routers.trends import router as trend_router
from web.routers.portfolio import router as portfolio_router
from web.routers.pilot import router as pilot_router
from web.routers.m5_extension import router as m5_extension_router
from web.routers.seven import router as seven_router
from web.routers.multi import router as multi_router
from web.routers.continuity import router as continuity_router
from web.routers.blend import router as blend_router
from web.routers.shorts import router as shorts_router
from web.routers.short_lab import router as short_lab_router
from web.routers.price_action import router as price_action_router
from web.routers.pa_moex import router as pa_moex_router
from web.routers.horizon import router as horizon_router
from web.routers.exits import router as exits_router
from web.routers.fractals import router as fractals_router
from web.routers.targets import router as targets_router
from web.routers.protect import router as protect_router
from web.routers.adaptive import router as adaptive_router
from web.routers.management import router as management_router
from web.routers.selection import router as selection_router
from web.routers.structure import router as structure_router
from web.routers.adapt import router as adapt_router
from web.routers.rotation import router as rotation_router
from web.routers.transition import router as transition_router
from web.routers.pulse import router as pulse_router
from web.routers.replay import router as replay_router
from analysis.contour import ACTIVE_SYMBOLS, FROZEN_DETAIL, FROZEN_SYMBOLS, is_frozen, is_stored

_INSTRUMENT_CACHE: dict = {"key": None, "rows": None}
_HOME_TICKERS = ACTIVE_SYMBOLS


def _instrument_cache_key() -> tuple:
    from analysis.history import MARKET_DIR
    from analysis.derived_periods import source_token
    from analysis.market_periods import moscow_now

    items = [str(moscow_now().date())]
    for symbol in _HOME_TICKERS:
        path = MARKET_DIR / f"{symbol}.sqlite"
        if path.exists():
            items.append((symbol, source_token(path)))
        else:
            items.append((symbol, 0, 0))
    return tuple(items)


def _warmup_daily() -> None:
    from analysis.chart_history import load_chart_frame
    from web.routers.charts import analyze_history
    from web.routers.scan import warm_daily_scan

    for symbol in _HOME_TICKERS:
        try:
            daily = load_chart_frame(symbol, "D")
            analyze_history(symbol, daily, "D", background=True)
            warm_daily_scan(symbol)
        except Exception:
            continue


def _home_state_path() -> Path:
    return upload_path().with_name(upload_path().stem + "_state.json")


def _persist_home() -> None:
    payload = {
        "ticker": _state["ticker"],
        "trades": _state["trades"],
        "equity": _state["equity"],
        "result": _state.get("result_json"),
        "compare": _state.get("compare_json"),
        "scheme": _state.get("scheme"),
    }
    path = _home_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _restore_home() -> None:
    path = upload_path()
    if path.exists() and _state["df"] is None:
        try:
            df = load_csv(path).between_time("07:00", "23:00")
            if not df.empty:
                _state["df"] = df
                saved = _home_state_path()
                ticker = "CSV"
                if saved.exists():
                    stored = json.loads(saved.read_text(encoding="utf-8"))
                    ticker = stored.get("ticker") or ticker
                    _state["trades"] = stored.get("trades") or []
                    _state["equity"] = stored.get("equity") or []
                    _state["result_json"] = stored.get("result")
                    _state["compare_json"] = stored.get("compare")
                    _state["scheme"] = stored.get("scheme")
                _state["ticker"] = ticker
        except Exception:
            return


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _restore_home()
    if "pytest" not in sys.modules and os.getenv("INVESTOR_WARMUP", "1") != "0":
        threading.Thread(target=_warmup_daily, name="daily-warmup", daemon=True).start()
    yield


app = FastAPI(title="Momentum Filter Trader", version="2.0", lifespan=lifespan)
app.include_router(chart_router)
app.include_router(scan_router)
app.include_router(scenario_history_router)
app.include_router(calendar_router)
app.include_router(replay_journal_router)
app.include_router(wavebook_router)
app.state.wavebook = True
app.include_router(market_data_router)
app.state.market_data = True
app.include_router(journal_router)
app.state.signal_journal = True
app.include_router(trend_router)
app.state.trends = True
app.include_router(portfolio_router)
app.state.portfolio_lab = True
app.include_router(pilot_router)
app.state.pilot = True
app.include_router(m5_extension_router)
app.state.m5_extension = True
app.include_router(seven_router)
app.state.seven = True
app.include_router(multi_router)
app.state.multi = True
app.include_router(continuity_router)
app.state.continuity = True
app.include_router(blend_router)
app.state.blend = True
app.include_router(shorts_router)
app.state.shorts = True
app.include_router(short_lab_router)
app.state.short_lab = True
app.include_router(price_action_router)
app.state.price_action = True
app.include_router(pa_moex_router)
app.state.pa_moex = True
app.include_router(horizon_router)
app.state.horizon = True
app.include_router(exits_router)
app.state.exits = True
app.include_router(fractals_router)
app.state.fractals = True
app.include_router(targets_router)
app.state.targets = True
app.include_router(protect_router)
app.state.protect = True
app.include_router(adaptive_router)
app.state.adaptive = True
app.include_router(management_router)
app.state.management = True
app.include_router(selection_router)
app.state.selection = True
app.include_router(structure_router)
app.state.structure = True
app.include_router(adapt_router)
app.state.adapt = True
app.include_router(rotation_router)
app.state.rotation = True
app.include_router(transition_router)
app.include_router(pulse_router)
app.include_router(replay_router)
app.state.replay = True
app.state.transition = True
app.state.pulse = True
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# ── Global state ──────────────────────────────────────────────────────────────
_state: dict = {
    "df":        None,   # current DataFrame
    "ticker":    "",
    "result":    None,   # last BacktestResult
    "compare":   None,   # scheme comparison dict
    "equity":    [],
    "trades":    [],
    "result_json": None,
    "compare_json": None,
    "scheme":    "",
}
_STATE_LOCK = threading.Lock()
_TICKER = re.compile(r"^[A-Z0-9]{1,16}$")
_DOWNLOAD_INTERVALS = {"1H", "D", "W"}


# ══════════════════════════════════════════════════════════════════════════════
# Request schemas
# ══════════════════════════════════════════════════════════════════════════════
class BacktestReq(BaseModel):
    csv_path:  Optional[str] = None
    scheme:    str           = "F"
    max_hold:  int           = 96
    time_from: Optional[str] = None   # "07:00"
    time_to:   Optional[str] = None   # "23:00"


class DownloadReq(BaseModel):
    ticker:    str
    days:      int  = 365 * 3
    interval:  str  = "1H"


# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    from config import RULES_VERSION

    return templates.TemplateResponse(request, "index.html", {"rules_version": RULES_VERSION})


@app.get("/check", response_class=HTMLResponse)
async def check_page(request: Request):
    return templates.TemplateResponse(request, "check.html")


@app.get("/te-guide", response_class=HTMLResponse)
async def te_guide_page(request: Request):
    from analysis.te_guide import GUIDE_URL, SECTIONS, SOURCE_DIFFERENCES, TABS_URL, WAVE_CARDS
    from analysis.te_fib_reference import FIB_MODES
    from analysis.te_manual_check import COMBINATION_MODELS, CORRECTION_FORMS, PATTERNS

    return templates.TemplateResponse(request, "te_guide.html", {
        "sections": SECTIONS,
        "wave_cards": WAVE_CARDS,
        "differences": SOURCE_DIFFERENCES,
        "guide_url": GUIDE_URL,
        "tabs_url": TABS_URL,
        "patterns": PATTERNS,
        "pattern_labels": {key: list(value.labels) for key, value in PATTERNS.items()},
        "combination_models": COMBINATION_MODELS,
        "combination_labels": {key: list(value[1]) for key, value in COMBINATION_MODELS.items()},
        "correction_forms": CORRECTION_FORMS,
        "fib_modes": FIB_MODES,
    })


class TEManualCheckReq(BaseModel):
    pattern: str
    prices: list[float]


class TECombinationCheckReq(BaseModel):
    pattern: str
    forms: list[str]


class TEFibReq(BaseModel):
    mode: str
    start: float
    end: float
    origin: float | None = None


class TEFibLevel(BaseModel):
    measurement: str
    price: float


class TEClusterReq(BaseModel):
    levels: list[TEFibLevel]
    width: float


@app.post("/api/te-guide/check")
async def te_manual_check(body: TEManualCheckReq):
    from analysis.te_manual_check import check_points

    try:
        return check_points(body.pattern, body.prices)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/te-guide/combination")
async def te_combination_check(body: TECombinationCheckReq):
    from analysis.te_manual_check import check_combination

    try:
        return check_combination(body.pattern, body.forms)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/te-guide/fibonacci")
async def te_fibonacci(body: TEFibReq):
    from analysis.te_fib_reference import calculate_levels

    try:
        return calculate_levels(body.mode, body.start, body.end, body.origin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/te-guide/clusters")
async def te_clusters(body: TEClusterReq):
    from analysis.te_fib_reference import check_clusters

    try:
        levels = [{"measurement": level.measurement, "price": level.price} for level in body.levels]
        return {"clusters": check_clusters(levels, body.width)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/finance", response_class=HTMLResponse)
async def finance_page(request: Request):
    from analysis.data_fingerprint import data_slice_id
    from analysis.event_research import verified_research
    from analysis.history import load_sqlite_daily
    from analysis.labels_ru import instrument_name
    from analysis.scenario_timeline import LIVE_POLICY
    from research.run_finance_backtest import finance_code_fingerprint

    # Старые 20-свечные итоги сохранены в research/finance, но не смешиваются с новой моделью.
    by_symbol = {}
    root = ROOT_DIR / "research" / "finance_event_v1"
    for path in sorted(root.glob("*/summary.json"), reverse=True):
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(saved, list):
                continue
            for row in saved:
                symbol = str(row.get("symbol", "")).upper()
                if symbol in _HOME_TICKERS and symbol not in by_symbol:
                    by_symbol[symbol] = row
        except (OSError, ValueError, TypeError, AttributeError):
            continue

    def money(value):
        if value is None:
            return "—"
        return f"{float(value):,.2f}".replace(",", " ").replace(".", ",")

    def status_ru(value):
        text = str(value or "").strip().lower()
        if text == "ok":
            return "условный расчёт"
        if text == "not_supported":
            return "нужна отдельная модель"
        if text == "unverified_snapshot":
            return "снимок не подтверждён"
        if text == "no_research":
            return "нет исследования"
        return str(value or "нет данных")

    rows = []
    for symbol in _HOME_TICKERS:
        row = by_symbol.get(symbol)
        if row is None:
            rows.append({
                "symbol": symbol,
                "name": instrument_name(symbol),
                "status": "нужен новый расчёт",
                "resolved": "—",
                "ambiguous": "—",
                "pnl": "—",
                "baseline": "—",
                "pending": True,
            })
            continue
        if row.get("status") == "ok":
            try:
                frame = load_sqlite_daily(symbol)
                source = verified_research(symbol, frame)
                confirmed = (row.get("policy") == LIVE_POLICY and source is not None
                             and row.get("financial_code_sha256") == finance_code_fingerprint()
                             and row.get("source_episodes_sha256") == source[0].get("episodes_sha256")
                             and row.get("snapshot", {}).get("ohlcv_sha256") == data_slice_id(frame))
            except (OSError, ValueError, KeyError, FileNotFoundError):
                confirmed = False
            if not confirmed:
                row = {"symbol": symbol, "status": "unverified_snapshot", "note": "Дневной ряд изменился после расчёта."}
        rows.append({
            "symbol": symbol,
            "name": instrument_name(symbol),
            "status": status_ru(row.get("status")),
            "resolved": row.get("resolved", "—"),
            "ambiguous": row.get("ambiguous", "—"),
            "pnl": money(row.get("pnl")),
            "baseline": money(row.get("baseline_pnl")),
            "note": row.get("note", ""),
            "pending": row.get("status") != "ok",
        })
    return templates.TemplateResponse(request, "finance.html", {"rows": rows, "finance_policy": LIVE_POLICY})


def _instrument_rows() -> list[dict]:
    from analysis.history import MARKET_DIR, daily_list_stats
    from analysis.labels_ru import instrument_name

    key = _instrument_cache_key()
    if _INSTRUMENT_CACHE["key"] == key and _INSTRUMENT_CACHE["rows"] is not None:
        return _INSTRUMENT_CACHE["rows"]
    rows = []
    for symbol in _HOME_TICKERS:
        path = MARKET_DIR / f"{symbol}.sqlite"
        if not path.exists():
            rows.append({"symbol": symbol, "name": instrument_name(symbol), "loaded": False})
            continue
        stats = daily_list_stats(symbol)
        from analysis.chart_history import load_chart_frame
        from analysis.data_times import series_times

        closed = load_chart_frame(symbol, "D")
        times = series_times(symbol, closed, timeframe="D")
        rows.append({
            "symbol": symbol,
            "name": instrument_name(symbol),
            "loaded": True,
            "start": stats["start"],
            "end": stats["end"],
            "bars": stats["bars"],
            "last": stats["last"],
            "change": stats["change"],
            "chart": f"/chart/{symbol}/view",
            "last_saved_candle": times["last_saved_candle"],
            "last_closed_candle": times["last_closed_candle"],
            "last_source_check_at": times["last_source_check_at"],
            "last_data_change_at": times["last_data_change_at"],
            "timezone": times["timezone"],
        })
    _INSTRUMENT_CACHE["key"] = key
    _INSTRUMENT_CACHE["rows"] = rows
    return rows


@app.get("/api/instruments")
async def instruments():
    rows = await asyncio.to_thread(_instrument_rows)
    return {"instruments": rows, "archive": "/scenarios", "storage_archive": "/api/archive"}


@app.get("/api/archive")
async def storage_archive_index():
    from analysis.history import MARKET_DIR
    from analysis.labels_ru import instrument_name

    rows = []
    for symbol in FROZEN_SYMBOLS:
        path = MARKET_DIR / f"{symbol}.sqlite"
        rows.append({
            "symbol": symbol,
            "name": instrument_name(symbol),
            "stored": path.exists(),
            "archive": f"/api/archive/{symbol}",
            "working_chart": False,
        })
    return {
        "active": list(ACTIVE_SYMBOLS),
        "frozen": rows,
        "note": "Архивное чтение не запускает обновление, прогрев и волновой анализ.",
    }


@app.get("/api/archive/{symbol}")
async def storage_archive_read(symbol: str):
    from analysis.history import load_sqlite_daily, market_db_path

    code = str(symbol or "").strip().upper()
    if not is_stored(code):
        raise HTTPException(404, "Этого инструмента нет в хранилище.")
    path = market_db_path(code)
    if not path.exists():
        raise HTTPException(404, "База инструмента в хранилище отсутствует.")
    frame = load_sqlite_daily(code)
    tail = [
        {
            "ts": str(pd.Timestamp(stamp)),
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "volume": float(row.volume),
        }
        for stamp, row in frame.tail(5).iterrows()
    ]
    return {
        "symbol": code,
        "mode": "archive_read",
        "analysis": False,
        "bars": int(len(frame)),
        "first": str(frame.index[0]),
        "last_saved_candle": str(frame.index[-1]),
        "last_saved_close": float(frame["close"].iloc[-1]),
        "tail": tail,
        "working_contour": is_frozen(code) is False,
        "note": "Это чтение сохранённых свечей. Волновой анализ, обновление и прогрев не запускаются.",
    }


class RefreshReq(BaseModel):
    ticker: Optional[str] = None


@app.post("/api/markets/refresh")
async def refresh_markets(req: RefreshReq):
    import importlib.util

    loader_path = ROOT_DIR / "data" / "load_markets.py"
    spec = importlib.util.spec_from_file_location("load_markets", loader_path)
    load_markets = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(load_markets)
    TICKERS = load_markets.TICKERS
    refresh_ticker = load_markets.refresh_ticker

    ticker = str(req.ticker or "").strip().upper()
    symbols = [ticker] if ticker else list(TICKERS)
    if ticker and ticker not in TICKERS:
        raise HTTPException(400, FROZEN_DETAIL if is_frozen(ticker) else "Этого инструмента нет в рабочем списке.")
    journal = []
    try:
        for symbol in symbols:
            journal.append(await asyncio.to_thread(refresh_ticker, symbol))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Не удалось обновить локальную историю. Проверьте подключение.") from exc
    _INSTRUMENT_CACHE["key"] = None
    _INSTRUMENT_CACHE["rows"] = None
    return {"ok": True, "journal": journal}


@app.get("/api/markets/refresh-log")
async def refresh_log():
    path = ROOT_DIR / "data" / "markets" / "refresh_log.jsonl"
    if not path.exists():
        return {"entries": []}
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"entries": entries[-50:]}


# ── Data management ───────────────────────────────────────────────────────────
def upload_path() -> Path:
    override = os.getenv("INVESTOR_UPLOAD_PATH", "").strip()
    return Path(override) if override else BASE_DIR / "static" / "uploaded.csv"


@app.post("/api/upload")
async def upload_csv(file: UploadFile):
    content = await file.read()
    if len(content) > 8_000_000:
        raise HTTPException(400, "Файл слишком большой. Загрузите таблицу свечей меньшего размера.")
    destination = upload_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix="investor_upload_", suffix=".csv", delete=False)
    tmp = Path(handle.name)
    try:
        handle.write(content)
        handle.close()
        df = load_csv(tmp).between_time("07:00", "23:00")
        if df.empty:
            raise ValueError("empty")
        tmp.replace(destination)
        ticker = (file.filename or "CSV").split("_")[0].upper()
        if not _TICKER.fullmatch(ticker):
            ticker = "CSV"
        with _STATE_LOCK:
            _state["df"]    = df
            _state["ticker"] = ticker
            _state["result"] = None
            _state["compare"] = None
            _state["result_json"] = None
            _state["compare_json"] = None
            _state["trades"] = []
            _state["equity"] = []
        _persist_home()
        return {
            "ok":     True,
            "rows":   len(df),
            "ticker": ticker,
            "from":   str(df.index[0]),
            "to":     str(df.index[-1]),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, "Не удалось прочитать свечи. Проверьте формат файла и даты.") from e
    finally:
        if tmp.exists() and tmp != destination:
            tmp.unlink(missing_ok=True)


@app.post("/api/download")
async def download_moex(req: DownloadReq):
    """Download fresh OHLCV from MOEX ISS and cache it."""
    ticker = str(req.ticker or "").strip().upper()
    interval = str(req.interval or "1H").strip().upper()
    if not _TICKER.fullmatch(ticker):
        raise HTTPException(400, "Некорректный код инструмента.")
    if interval not in _DOWNLOAD_INTERVALS:
        raise HTTPException(400, "Такой интервал загрузки не поддерживается.")
    if req.days < 1 or req.days > 3650:
        raise HTTPException(400, "Число дней загрузки должно быть от 1 до 3650.")
    try:
        to_dt   = datetime.now()
        from_dt = to_dt - timedelta(days=req.days)
        df = await asyncio.to_thread(fetch_moex, ticker, from_dt, to_dt, interval)
        if df.empty:
            raise ValueError(f"No data returned for {ticker}")
        df = df.between_time("07:00", "23:00")

        folder = ROOT_DIR / "data" / "downloads"
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{ticker}_moex_{interval}.csv"
        save_csv(df, out)

        with _STATE_LOCK:
            _state["df"]     = df
            _state["ticker"] = ticker
            _state["result"] = None
            _state["compare"] = None
        return {
            "ok":     True,
            "rows":   len(df),
            "ticker": ticker,
            "from":   str(df.index[0]),
            "to":     str(df.index[-1]),
            "saved":  str(out),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, "Не удалось загрузить данные. Проверьте биржевой код и подключение.") from e


# ── Backtest ──────────────────────────────────────────────────────────────────
@app.post("/api/backtest")
async def run_backtest(req: BacktestReq):
    df = _get_df(req)
    scheme_key = req.scheme.upper()
    if scheme_key not in SCHEMES:
        raise HTTPException(400, f"Неизвестная схема '{scheme_key}'. Допустимы: {list(SCHEMES)}")

    if req.max_hold < 1 or req.max_hold > 10_000:
        raise HTTPException(400, "Горизонт удержания должен быть от 1 до 10000 свечей.")
    scheme = SCHEMES[scheme_key]
    engine = BacktestEngine(scheme=scheme, max_hold=req.max_hold)
    r      = await asyncio.to_thread(engine.run, df, _state["ticker"])

    with _STATE_LOCK:
        _state["result"] = r
        _state["equity"] = r.equity
        _state["trades"] = _serialise_trades(r.trade_list)
        _state["scheme"] = scheme_key

    avg_e = float(np.mean([t.entry for t in r.trade_list])) if r.trade_list else 1.0
    payload = _result_to_json(r, avg_e, scheme.label)
    with _STATE_LOCK:
        _state["result_json"] = payload
    _persist_home()
    return payload


@app.post("/api/compare")
async def compare_schemes(req: BacktestReq):
    """Run all 7 schemes on the current data and return comparison table."""
    df = _get_df(req)
    if req.max_hold < 1 or req.max_hold > 10_000:
        raise HTTPException(400, "Горизонт удержания должен быть от 1 до 10000 свечей.")
    engine   = BacktestEngine(max_hold=req.max_hold)
    results  = await asyncio.to_thread(engine.run_scheme_comparison, df, _state["ticker"])
    with _STATE_LOCK:
        _state["compare"] = results

    rows = []
    for key, r in results.items():
        avg_e = float(np.mean([t.entry for t in r.trade_list])) if r.trade_list else 1.0
        rows.append({
            "key":      key,
            "label":    r.scheme_label,
            "trades":   r.trades,
            "wr_pct":   round(r.wr * 100, 1),
            "total_pct":round(r.total_pct, 2),
            "pf":       round(r.profit_factor, 2),
            "sharpe":   round(r.sharpe, 2),
            "max_dd_pct": round(r.max_dd_pct, 2),
            "expectancy": round(r.expectancy, 3),
        })
    rows.sort(key=lambda x: -x["wr_pct"])
    payload = {"schemes": rows}
    with _STATE_LOCK:
        _state["compare_json"] = payload
    _persist_home()
    return payload


# ── Chart ──────────────────────────────────────────────────────────────────────
@app.get("/api/chart")
async def get_chart(max_candles: int = 700, scheme: str = "F"):
    if _state["df"] is None:
        raise HTTPException(400, "Сначала загрузите данные.")

    df     = _state["df"].tail(max_candles).copy()
    trades = _state["trades"]
    equity = _state["equity"]

    # If result uses different scheme, recalculate signals for overlay only
    fig = _build_chart(df, trades, equity)
    return JSONResponse(content=json.loads(fig.to_json()))


# ── Utility ───────────────────────────────────────────────────────────────────
@app.get("/api/status")
async def status():
    df = _state["df"]
    r  = _state["result"]
    saved = _state.get("result_json") or {}
    return {
        "data_loaded":   df is not None,
        "rows":          len(df) if df is not None else 0,
        "ticker":        _state["ticker"],
        "backtest_done": r is not None or bool(saved),
        "trades":        len(_state["trades"]),
        "wr_pct":        round(r.wr * 100, 1) if r else saved.get("wr_pct"),
        "scheme":        _state.get("scheme") or "",
        "result":        saved or None,
    }


@app.get("/api/result")
async def last_result():
    saved = _state.get("result_json")
    if not saved:
        raise HTTPException(404, "Сохранённого результата проверки нет.")
    return saved


@app.get("/api/schemes")
async def list_schemes():
    return {k: v.label for k, v in SCHEMES.items()}


@app.get("/api/export")
async def export_trades():
    """Download trade list as CSV."""
    trades = _state["trades"]
    if not trades:
        raise HTTPException(404, "Нет сделок для выгрузки.")
    df_out = pd.DataFrame(trades)
    buf    = io.StringIO()
    df_out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=trades.csv"},
    )


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _safe_csv_path(raw: str) -> Path:
    path = Path(raw)
    resolved = path.resolve() if path.is_absolute() else (ROOT_DIR / path).resolve()
    allowed = ((ROOT_DIR / "data").resolve(), (BASE_DIR / "static").resolve())
    if resolved.suffix.lower() != ".csv" or not any(resolved.is_relative_to(root) for root in allowed):
        raise HTTPException(400, "Можно читать только CSV из каталога данных программы.")
    if not resolved.is_file():
        raise HTTPException(400, "Указанный файл со свечами не найден.")
    return resolved


def _get_df(req: BacktestReq) -> pd.DataFrame:
    df = _state["df"]
    if df is None:
        if req.csv_path:
            try:
                df = load_csv(_safe_csv_path(req.csv_path)).between_time("07:00", "23:00")
                with _STATE_LOCK:
                    _state["df"] = df
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(400, "Не удалось прочитать указанный файл со свечами.") from e
        else:
            raise HTTPException(400, "Сначала загрузите файл CSV.")
    return df


def _serialise_trades(trade_list) -> list[dict]:
    return [
        {
            "idx":        i + 1,
            "entry_dt":   str(t.entry_dt)[:16],
            "exit_dt":    str(t.exit_dt)[:16],
            "entry":      round(float(t.entry), 2),
            "exit":       round(float(t.exit_price), 2),
            "pnl":        round(float(t.pnl), 2),
            "pnl_pct":    round(float(t.pnl_pct), 2),
            "hold":       int(t.hold_bars),
            "reason":     str(t.reason),
            "tps_hit":    int(t.tp_levels_hit),
            "win":        bool(t.win),
        }
        for i, t in enumerate(trade_list)
    ]


def _result_to_json(r: BacktestResult, avg_e: float, scheme_label: str) -> dict:
    return {
        "ticker":      _state["ticker"],
        "scheme":      scheme_label,
        "trades":      int(r.trades),
        "wins":        int(r.wins),
        "losses":      int(r.losses),
        "wr_pct":      round(float(r.wr) * 100, 1),
        "total_pct":   round(float(r.total_pct), 2),
        "avg_win":     round(float(r.avg_win), 2),
        "avg_loss":    round(float(r.avg_loss), 2),
        "pf":          round(float(r.profit_factor), 2),
        "max_dd_pct":  round(float(r.max_drawdown) / avg_e * 100, 2),
        "sharpe":      round(float(r.sharpe), 2),
        "expectancy":  round(float(r.expectancy), 3),
        "exit_dist":   {k: int(v) for k, v in r.exit_counts.items()},
        "equity":      r.equity,
        "trade_list":  _state["trades"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Chart builder
# ══════════════════════════════════════════════════════════════════════════════
def _build_chart(df: pd.DataFrame, trades: list, equity: list) -> go.Figure:
    from core.indicators import ema as _ema

    has_equity = len(equity) > 1
    n_rows     = 3 if has_equity else 2
    row_h      = [0.55, 0.15, 0.30] if has_equity else [0.72, 0.28]
    titles     = (
        ("Цена, скользящие средние и сделки", "Объём", "Накопленный результат")
        if has_equity
        else ("Цена, скользящие средние и сделки", "Объём")
    )

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        row_heights=row_h,
        subplot_titles=titles,
        vertical_spacing=0.04,
    )

    dates = df.index.tolist()

    # ── 1. Candlestick ────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=dates,
        open=df["open"], high=df["high"],
        low=df["low"],   close=df["close"],
        name="Цена",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a",  decreasing_fillcolor="#ef5350",
    ), row=1, col=1)

    for span, color, name in [(20, "#FFD54F", "Скользящая средняя, 20 свечей"), (200, "#42A5F5", "Скользящая средняя, 200 свечей")]:
        fig.add_trace(go.Scatter(
            x=dates, y=_ema(df["close"], span).values,
            name=name, mode="lines",
            line=dict(color=color, width=1.2), opacity=0.75,
        ), row=1, col=1)

    # ATR bands (SL reference)
    atr_period = 14 if len(df) >= 14 else max(2, len(df))
    high, low, prev_close = df["high"], df["low"], df["close"].shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    at14 = true_range.ewm(alpha=1 / atr_period, min_periods=2, adjust=False).mean()
    sl_band = df["close"] - 1.8 * at14
    if sl_band.notna().any():
        fig.add_trace(go.Scatter(
            x=dates, y=sl_band.values,
            name="Условный уровень ограничения убытка", mode="lines",
            line=dict(color="#ef5350", width=1.4, dash="dot"), opacity=0.85,
        ), row=1, col=1)

    # ── Trade markers ─────────────────────────────────────────────────────────
    visible_set = set(str(d)[:16] for d in dates)
    for color, label, sym, subset in [
        ("#26a69a", "Удачный вход",  "triangle-up",   [t for t in trades if t["win"]]),
        ("#ef5350", "Убыточный вход", "triangle-down",  [t for t in trades if not t["win"]]),
    ]:
        xs, ys, txts = [], [], []
        for t in subset:
            if t["entry_dt"] not in visible_set:
                continue
            match = next((d for d in dates if str(d)[:16] == t["entry_dt"]), None)
            if match is None:
                continue
            xs.append(match)
            ys.append(t["entry"])
            reason = {"TP2": "вторая цель", "TP3": "третья цель", "TP4": "четвёртая цель",
                      "SL": "ограничение убытка", "TIME": "по сроку", "END": "конец данных"}.get(t["reason"], "другое условие")
            result = f"{t['pnl_pct']:+.2f}".replace(".", ",")
            txts.append(f"Сделка {t['idx']} · {reason}<br>Целей достигнуто {t['tps_hit']}<br>{result} % · {t['hold']} ч")
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name=label,
                marker=dict(symbol=sym, size=9, color=color,
                            line=dict(width=1, color="#0d1117")),
                text=txts, hoverinfo="text+x",
            ), row=1, col=1)

    # ── 2. Volume bars ────────────────────────────────────────────────────────
    vol_colors = [
        "#26a69a" if c >= o else "#ef5350"
        for c, o in zip(df["close"], df["open"])
    ]
    fig.add_trace(go.Bar(
        x=dates, y=df["volume"].values,
        name="Объём", marker_color=vol_colors, opacity=0.6,
        showlegend=False,
    ), row=2, col=1)

    # Volume MA
    vol_ma = df["volume"].rolling(20).mean()
    fig.add_trace(go.Scatter(
        x=dates, y=vol_ma.values,
        name="Средний объём 20", mode="lines",
        line=dict(color="#FFD54F", width=1), opacity=0.8,
        showlegend=False,
    ), row=2, col=1)

    # ── 3. Equity curve ───────────────────────────────────────────────────────
    if has_equity:
        eq_x = list(range(len(equity)))
        peak = np.maximum.accumulate(equity)
        dd   = [e - p for e, p in zip(equity, peak)]

        fig.add_trace(go.Scatter(
            x=eq_x, y=equity, name="Накопленный результат",
            mode="lines", line=dict(color="#7C4DFF", width=2),
            fill="tozeroy", fillcolor="rgba(124,77,255,0.10)",
        ), row=3, col=1)

        # Drawdown shading
        fig.add_trace(go.Scatter(
            x=eq_x, y=dd, name="Снижение от максимума",
            mode="lines", line=dict(color="#ef5350", width=1),
            fill="tozeroy", fillcolor="rgba(239,83,80,0.12)",
        ), row=3, col=1)

        fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.15)",
                      line_width=1, row=3, col=1)

        # Annotate peak
        pk_val = float(max(equity))
        pk_idx = equity.index(pk_val) if pk_val in equity else 0
        if pk_val != 0:
            fig.add_annotation(
                x=pk_idx, y=pk_val, row=3, col=1,
                text=f"Максимум {pk_val:+.1f}",
                showarrow=True, arrowhead=2, arrowcolor="#7C4DFF",
                font=dict(size=10, color="#a78bfa"), ax=40, ay=-20,
            )

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter,'Segoe UI',sans-serif", size=12, color="#c9d1d9"),
        autosize=True,
        margin=dict(l=60, r=20, t=78, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0, font=dict(size=11)),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        barmode="overlay",
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.03)",
        zeroline=False,
        showgrid=True,
        tickformatstops=[
            dict(dtickrange=[None, 3600000], value="%H:%M"),
            dict(dtickrange=[3600000, 86400000], value="%d.%m %H:%M"),
            dict(dtickrange=[86400000, 604800000], value="%d.%m"),
            dict(dtickrange=[604800000, None], value="%d.%m.%Y"),
        ],
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.03)", zeroline=False, showgrid=True)

    return fig
