"""Согласованный снимок OHLCV из SQLite. Хеш основного файла для WAL не используется."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd

from analysis.data_fingerprint import data_slice_id
from config import RULES_VERSION

SNAPSHOT_VERSION = "ohlcv-sqlite-v1"


def read_timeframe(path: Path, timeframe: str) -> pd.DataFrame:
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        conn.execute("BEGIN")
        frame = pd.read_sql_query(
            "SELECT ts, open, high, low, close, volume, value, source FROM candles WHERE timeframe=? ORDER BY ts",
            conn,
            params=(timeframe,),
        )
        conn.execute("COMMIT")
    finally:
        conn.close()
    if frame.empty:
        raise FileNotFoundError(path.name)
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame.set_index("ts")


def snapshot_record(path: Path, symbol: str, timeframe: str, frame: pd.DataFrame, *, rules: str = RULES_VERSION) -> dict:
    digest = data_slice_id(frame) if timeframe == "D" else _any_slice(frame)
    wal = Path(str(path) + "-wal")
    return {
        "method": SNAPSHOT_VERSION,
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "path": path.name,
        "bars": int(len(frame)),
        "start": str(frame.index[0]),
        "end": str(frame.index[-1]),
        "ohlcv_sha256": digest,
        "rules_version": rules,
        "snapshot_id": f"{symbol.upper()}:{timeframe}:{digest[:16]}:{rules}",
        "wal_present": wal.exists(),
        "note": "Идентификатор считается по прочитанным строкам внутри транзакции, а не по хешу файла SQLite.",
    }


def _any_slice(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256(b"investor-ohlcv-v1\n")
    fields = frame[["open", "high", "low", "close", "volume"]]
    for stamp, *values in fields.itertuples(index=True, name=None):
        line = "|".join([pd.Timestamp(stamp).isoformat(), *(float(value).hex() for value in values)])
        digest.update((line + "\n").encode("ascii"))
    return digest.hexdigest()
