"""Кэш воспроизводимого разбора; старые файлы исследований не изменяются."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from analysis.models import WaveCount

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "chart_analysis_v2"
SCHEMA = 2


def cache_enabled() -> bool:
    return "pytest" not in sys.modules and os.getenv("INVESTOR_ANALYSIS_CACHE", "1") != "0"


def _key_digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _path_for(key: str) -> Path:
    return CACHE_DIR / f"{_key_digest(key)}.json"


def _encoded(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _reject_constant(value: str):
    raise ValueError(f"Некорректное число в кэше: {value}")


def load_cached_analysis(key: str) -> dict | None:
    if not cache_enabled():
        return None
    try:
        envelope = json.loads(_path_for(key).read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if not isinstance(envelope, dict) or set(envelope) != {"schema", "key_sha256", "payload", "payload_sha256"}:
            return None
        if envelope["schema"] != SCHEMA or envelope["key_sha256"] != _key_digest(key):
            return None
        payload = envelope["payload"]
        if not isinstance(payload, dict) or set(payload) != {"counts", "found", "higher_count", "extra"}:
            return None
        if hashlib.sha256(_encoded(payload)).hexdigest() != envelope["payload_sha256"]:
            return None
        if not isinstance(payload["counts"], list) or not isinstance(payload["found"], list) or not isinstance(payload["extra"], dict):
            return None
        counts = [WaveCount(**item) for item in payload["counts"]]
        found = [WaveCount(**item) for item in payload["found"]]
        higher_raw = payload["higher_count"]
        higher_count = None if higher_raw is None else WaveCount(**higher_raw)
        return {"counts": counts, "found": found, "higher_count": higher_count, "extra": payload["extra"]}
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return None


def save_cached_analysis(key: str, result: dict) -> None:
    if not cache_enabled():
        return
    try:
        payload = {
            "counts": [item.to_dict() for item in result.get("counts") or []],
            "found": [item.to_dict() for item in result.get("found") or []],
            "higher_count": None if result.get("higher_count") is None else result["higher_count"].to_dict(),
            "extra": result.get("extra") or {},
        }
        envelope = {"schema": SCHEMA, "key_sha256": _key_digest(key), "payload": payload,
                    "payload_sha256": hashlib.sha256(_encoded(payload)).hexdigest()}
        raw = _encoded(envelope)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _path_for(key)
        temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError):
        # Если кэш недоступен, результат расчёта всё равно возвращается пользователю.
        return
