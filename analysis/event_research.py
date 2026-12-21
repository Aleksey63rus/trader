"""Проверяемые исследования сценариев по неизменному дневному срезу."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import numpy as np

from analysis.data_fingerprint import data_slice_id
from analysis.history import ROOT, WARMUP_BARS, normalize_symbol, quality_report
from analysis.market_periods import WEEK_POLICY
from analysis.scenario_timeline import LIVE_POLICY
from config import RULES_VERSION

EVENT_ROOT = ROOT / "research" / "scenario_event_v1"


def code_fingerprint() -> str:
    """Идентифицирует реализацию, которой формируются и проверяются выпуски."""
    digest = hashlib.sha256()
    paths = sorted((ROOT / "analysis").glob("*.py")) + sorted((ROOT / "core").glob("*.py"))
    paths += [ROOT / "config.py", ROOT / "research" / "run_event_research.py"]
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def encode_frame(frame: pd.DataFrame) -> bytes:
    """Точные двоичные значения OHLCV; JSON не округляет цены."""
    columns = ["open", "high", "low", "close", "volume"]
    rows = [[pd.Timestamp(stamp).isoformat(), *(float(value).hex() for value in values)]
            for stamp, *values in frame[columns].itertuples(index=True, name=None)]
    return json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def decode_frame(raw: bytes) -> pd.DataFrame:
    rows = json.loads(raw)
    return pd.DataFrame([[float.fromhex(value) for value in row[1:]] for row in rows],
                        index=pd.to_datetime([row[0] for row in rows]),
                        columns=["open", "high", "low", "close", "volume"])


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _check_coverage(frame: pd.DataFrame, rows: list[dict]) -> None:
    covered = bytearray(len(frame))
    for row in rows:
        start = int(row["formed_idx"])
        end = start + int(row["observations"]) - 1
        if (start < WARMUP_BARS or end < start or end >= len(frame)
                or row["formed_at"] != str(frame.index[start]) or row["last_seen"] != str(frame.index[end])):
            raise ValueError("Даты журнала не соответствуют полному снимку.")
        covered[start:end + 1] = b"\x01" * (end - start + 1)
    if len(frame) <= WARMUP_BARS or not all(covered[WARMUP_BARS:]):
        raise ValueError("История выпусков не покрывает все даты после прогрева.")


def publish_research(symbol: str, frame: pd.DataFrame, rows: list[dict], *, code_sha256: str) -> Path:
    """Публикует новый снимок и журнал вместе, не перезаписывая прежние исследования."""
    code = normalize_symbol(symbol)
    if not code_sha256 or code_sha256 != code_fingerprint():
        raise ValueError("Версия кода исследования не совпадает с текущей.")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Дневной ряд пуст или даты повторяются.")
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    quality = quality_report(frame, code)
    if not np.isfinite(values).all() or (values[:, 4] < 0).any() or quality["bad_ohlc"]:
        raise ValueError("Дневной ряд не прошёл проверку качества.")
    digest = data_slice_id(frame)
    expected_snapshot = f"{code}:D:{digest[:16]}:{RULES_VERSION}"
    usable = [row for row in rows if row.get("kind") != "unlabeled"]
    if any(row.get("data_snapshot_id") != expected_snapshot or row.get("horizon_bars") is not None
           or row.get("symbol") != code or row.get("rules_version") != RULES_VERSION for row in usable):
        raise ValueError("Журнал не относится к выбранному снимку и политике.")
    _check_coverage(frame, rows)
    snapshot_raw = encode_frame(frame)
    episodes_raw = json.dumps({"E5": rows}, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    meta = {"symbol": code, "snapshot": expected_snapshot, "policy": LIVE_POLICY, "rules_version": RULES_VERSION,
            "week_policy": WEEK_POLICY,
            "snapshot_method": "single-frame-ohlcv-v1", "daily_data_sha256": digest,
            "snapshot_sha256": sha256(snapshot_raw), "episodes_sha256": sha256(episodes_raw),
            "code_sha256": code_sha256, "quality": quality, "bars": len(frame), "warmup_bars": WARMUP_BARS,
            "start": str(frame.index[0]), "end": str(frame.index[-1])}
    root = EVENT_ROOT.resolve()
    parent = (root / code).resolve()
    if parent.parent != root:
        raise ValueError("Каталог исследования находится вне предназначенного корня.")
    parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    temporary = parent / ("." + run_id + ".tmp")
    temporary.mkdir(exist_ok=False)
    (temporary / "snapshot.json").write_bytes(snapshot_raw)
    (temporary / "episodes.json").write_bytes(episodes_raw)
    (temporary / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    destination = parent / run_id
    if temporary.resolve().parent != parent or destination.resolve().parent != parent:
        raise ValueError("Каталог публикации находится вне предназначенного инструмента.")
    temporary.replace(destination)
    return destination


def verified_research(symbol: str, frame: pd.DataFrame) -> tuple[dict, list[dict]] | None:
    """Проверяет журнал, полный снимок и совпадение доступного префикса с графиком."""
    code = normalize_symbol(symbol)
    for directory in sorted((EVENT_ROOT / code).glob("*"), reverse=True):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        try:
            meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            snapshot_raw = (directory / "snapshot.json").read_bytes()
            episodes_raw = (directory / "episodes.json").read_bytes()
            if (meta.get("symbol") != code or meta.get("policy") != LIVE_POLICY
                    or meta.get("week_policy") != WEEK_POLICY
                    or meta.get("rules_version") != RULES_VERSION
                    or meta.get("snapshot_method") != "single-frame-ohlcv-v1"
                    or meta.get("snapshot_sha256") != sha256(snapshot_raw)
                    or meta.get("episodes_sha256") != sha256(episodes_raw)
                    or meta.get("code_sha256") != code_fingerprint()
                    or meta.get("warmup_bars") != WARMUP_BARS):
                continue
            saved = decode_frame(snapshot_raw)
            overlap = min(len(frame), len(saved))
            if (len(frame) == 0
                    or meta.get("daily_data_sha256") != data_slice_id(saved)
                    or meta.get("bars") != len(saved)
                    or data_slice_id(saved.iloc[:overlap]) != data_slice_id(frame.iloc[:overlap])
                    or meta.get("quality", {}).get("bad_ohlc") != 0):
                continue
            rows = json.loads(episodes_raw)["E5"]
            _check_coverage(saved, rows)
            usable = [row for row in rows if row.get("kind") != "unlabeled"]
            if any(row.get("data_snapshot_id") != meta.get("snapshot")
                   or row.get("symbol") != code or row.get("timeframe") != "D"
                   or row.get("rules_version") != RULES_VERSION or row.get("horizon_bars") is not None
                   for row in usable):
                continue
            for row in usable:
                start = int(row["formed_idx"])
                end = start + int(row["observations"]) - 1
                if (start < 0 or end >= len(saved) or end < start
                        or row["formed_at"] != str(saved.index[start])
                        or row["last_seen"] != str(saved.index[end])
                        or float(row["close"]) != float(saved.close.iloc[start])):
                    raise ValueError("Выпуск не соответствует сохранённому снимку.")
            return meta, rows
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            continue
    return None
