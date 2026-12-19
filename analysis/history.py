"""Единый информационный срез: полная история для расчёта, хвост только для показа."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from config import RULES_VERSION
from core.data_loader import load_csv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESEARCH_DIR = DATA_DIR / "research"
DISPLAY_BARS = 220
WARMUP_BARS = 80
HORIZON_BARS = 20


def snapshot_path(symbol: str) -> tuple[Path, str]:
    """Сначала исследовательский снимок ISS, иначе самый длинный локальный дневной ряд тикера."""
    code = symbol.upper()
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


def load_history(symbol: str) -> tuple[pd.DataFrame, str, str]:
    path, source = snapshot_path(symbol)
    return load_csv(path), path.name, source


def snapshot_id(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return f"{path.stem}:{digest}:{RULES_VERSION}"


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
