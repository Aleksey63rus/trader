"""Дисковый кэш готового волнового разбора. Повторное открытие графика не считает волны заново."""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
from pathlib import Path

from analysis.models import WaveCount

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "chart_analysis"


def cache_enabled() -> bool:
    if "pytest" in sys.modules:
        return False
    return os.getenv("INVESTOR_ANALYSIS_CACHE", "1") != "0"


def _path_for(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.pkl"


def _count_from_dict(payload: dict) -> WaveCount:
    return WaveCount(**payload)


def load_cached_analysis(key: str) -> dict | None:
    if not cache_enabled():
        return None
    path = _path_for(key)
    if not path.exists():
        return None
    try:
        payload = pickle.loads(path.read_bytes())
        counts = [_count_from_dict(item) for item in payload.get("counts") or []]
        found = [_count_from_dict(item) for item in payload.get("found") or []]
        higher_raw = payload.get("higher_count")
        higher_count = None if not higher_raw else _count_from_dict(higher_raw)
        extra = payload.get("extra") or {}
    except (OSError, pickle.PickleError, TypeError, ValueError, KeyError, AttributeError):
        return None
    return {
        "counts": counts,
        "found": found,
        "higher_count": higher_count,
        "extra": extra,
    }


def save_cached_analysis(key: str, result: dict) -> None:
    if not cache_enabled():
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "counts": [item.to_dict() for item in result.get("counts") or []],
        "found": [item.to_dict() for item in result.get("found") or []],
        "higher_count": None if result.get("higher_count") is None else result["higher_count"].to_dict(),
        "extra": result.get("extra") or {},
    }
    path = _path_for(key)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        tmp.replace(path)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        return
