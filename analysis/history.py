"""Единый информационный срез: полная история для расчёта, хвост только для показа."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path

import pandas as pd

from config import RULES_VERSION
from core.data_loader import load_csv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESEARCH_DIR = DATA_DIR / "research"
MARKET_DIR = DATA_DIR / "markets"
_SNAPSHOT_CACHE: dict[tuple[str, int, int, str], str] = {}
DISPLAY_BARS = 220
WARMUP_BARS = 80
HORIZON_BARS = 20
POINT_SYMBOLS = {"IMOEX", "IMOEX2", "IMOEXF"}
_SYMBOL = re.compile(r"^[A-Z0-9]{1,16}$")


def normalize_symbol(symbol: str) -> str:
    code = str(symbol or "").strip().upper()
    if not _SYMBOL.fullmatch(code):
        raise ValueError("Некорректный код инструмента.")
    return code


def market_db_path(symbol: str) -> Path:
    code = normalize_symbol(symbol)
    path = (MARKET_DIR / f"{code}.sqlite").resolve()
    if path.parent != MARKET_DIR.resolve():
        raise ValueError("Некорректный код инструмента.")
    return path


def load_sqlite_daily(symbol: str) -> pd.DataFrame:
    path = market_db_path(symbol)
    if not path.exists():
        raise FileNotFoundError(normalize_symbol(symbol))
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query(
            "SELECT ts, open, high, low, close, volume, value FROM candles WHERE timeframe='D' ORDER BY ts",
            conn,
        )
    finally:
        conn.close()
    if frame.empty:
        raise FileNotFoundError(symbol.upper())
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame.set_index("ts")


def daily_list_stats(symbol: str) -> dict:
    """Хвост дневного ряда для списка инструментов. Полную историю не читает."""
    path = market_db_path(symbol)
    if not path.exists():
        raise FileNotFoundError(normalize_symbol(symbol))
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        bounds = conn.execute(
            "SELECT MIN(ts), MAX(ts), COUNT(*) FROM candles WHERE timeframe='D'"
        ).fetchone()
        tail = conn.execute(
            "SELECT ts, close FROM candles WHERE timeframe='D' ORDER BY ts DESC LIMIT 2"
        ).fetchall()
    finally:
        conn.close()
    if not bounds or not bounds[2] or not tail:
        raise FileNotFoundError(symbol.upper())
    last_close = float(tail[0][1])
    previous = float(tail[1][1]) if len(tail) > 1 else last_close
    return {
        "start": str(pd.Timestamp(bounds[0]).date()),
        "end": str(pd.Timestamp(bounds[1]).date()),
        "bars": int(bounds[2]),
        "last": last_close,
        "previous": previous,
        "change": last_close - previous,
    }


def bad_ohlc_dates(frame: pd.DataFrame) -> list[str]:
    bad = (
        (frame["high"] < frame["low"])
        | (frame["open"] > frame["high"])
        | (frame["open"] < frame["low"])
        | (frame["close"] > frame["high"])
        | (frame["close"] < frame["low"])
        | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    return [str(pd.Timestamp(stamp).date()) for stamp in frame.index[bad]]


def last_bar_is_open(history: pd.DataFrame, timeframe: str, now=None) -> bool:
    """Последняя свеча ещё не закрыта, если её период не закончился."""
    if history is None or history.empty:
        return False
    stamp = pd.Timestamp(history.index[-1])
    clock = pd.Timestamp(now) if now is not None else pd.Timestamp.now()
    code = str(timeframe or "D").upper()
    if code == "D":
        return stamp.normalize() >= clock.normalize()
    if code == "W":
        week_end = stamp.normalize() + pd.Timedelta(days=(4 - stamp.dayofweek) % 7)
        return clock.normalize() <= week_end and stamp.normalize() >= (clock.normalize() - pd.Timedelta(days=6))
    hours = {"1H": 1, "2H": 2, "4H": 4, "8H": 8}.get(code)
    if hours is None:
        return False
    return stamp + pd.Timedelta(hours=hours) > clock


def snapshot_path(symbol: str, *, live: bool = False) -> tuple[Path, str]:
    """Исходный эксперимент читает снимок этапа E. Живой график берёт полную базу тикера, если она есть."""
    code = normalize_symbol(symbol)
    market = market_db_path(code)
    if live and market.exists():
        return market, "MOEX ISS sqlite"
    research = RESEARCH_DIR / f"{code}_ISS_D.csv"
    if research.exists():
        return research, "MOEX ISS candles"

    def owned(path: Path) -> bool:
        return path.name.split("_", 1)[0] == code

    daily = sorted(path for path in DATA_DIR.glob(f"{code}_*_D.csv") if owned(path))
    if not daily:
        daily = sorted(path for path in DATA_DIR.glob(f"{code}_*.csv") if owned(path))
    if not daily:
        raise FileNotFoundError(code)
    longest = max(daily, key=lambda path: path.stat().st_size)
    return longest, "local CSV"


def load_history(symbol: str, *, live: bool = False) -> tuple[pd.DataFrame, str, str]:
    path, source = snapshot_path(symbol, live=live)
    if path.suffix == ".sqlite":
        return load_sqlite_daily(symbol), path.name, source
    return load_csv(path), path.name, source


def snapshot_id(path: Path, *, rules_version: str = RULES_VERSION) -> str:
    stat = path.stat()
    cache_key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size), rules_version)
    cached = _SNAPSHOT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    snapshot = f"{path.stem}:{digest}:{rules_version}"
    if len(_SNAPSHOT_CACHE) > 64:
        _SNAPSHOT_CACHE.clear()
    _SNAPSHOT_CACHE[cache_key] = snapshot
    return snapshot


def display_tail(frame: pd.DataFrame, bars: int) -> pd.DataFrame:
    width = max(80, min(int(bars), 2000))
    return frame.tail(width)


def quality_report(frame: pd.DataFrame, symbol: str) -> dict:
    """Проверка ряда без склейки и без скрытия нескорректированных цен."""
    notes: list[str] = []
    if frame.index.has_duplicates:
        notes.append("есть дубликаты времени")
    if not frame.index.is_monotonic_increasing:
        notes.append("даты не упорядочены")
    gaps = frame.index.to_series().diff().dt.days.fillna(1)
    long_gaps = int((gaps > 5).sum())
    if long_gaps:
        notes.append(f"календарных разрывов больше 5 дней: {long_gaps}")
    bad = (
        (frame["high"] < frame["low"])
        | (frame["open"] > frame["high"])
        | (frame["open"] < frame["low"])
        | (frame["close"] > frame["high"])
        | (frame["close"] < frame["low"])
        | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    if int(bad.sum()):
        notes.append(f"баров с плохим OHLC: {int(bad.sum())}")
    jump = frame["close"].pct_change().abs()
    breaks = int((jump > 0.20).sum())
    volume_zero = int((frame["volume"] <= 0).sum())
    volume_usable = volume_zero < len(frame)
    if not volume_usable:
        notes.append("сопоставимый объём отсутствует, объёмный признак недоступен")
    notes.append("цены нескорректированные, отдельного adjusted close нет")
    return {
        "symbol": symbol,
        "bars": int(len(frame)),
        "start": str(frame.index[0].date()) if len(frame) else None,
        "end": str(frame.index[-1].date()) if len(frame) else None,
        "duplicate_timestamps": int(frame.index.duplicated().sum()),
        "long_gaps": long_gaps,
        "bad_ohlc": int(bad.sum()),
        "close_jumps_over_20pct": breaks,
        "volume_zero_bars": volume_zero,
        "volume_usable": volume_usable,
        "adjusted_close": False,
        "notes": notes,
    }
