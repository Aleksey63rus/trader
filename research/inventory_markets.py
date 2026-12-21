"""Список снимков 23 баз. Ряды не обрезаются и не склеиваются."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import MARKET_DIR, load_sqlite_daily, quality_report
from research.archive_guard import require_original_rules

TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)

OUT = ROOT / "research" / "stage_e1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_one(symbol: str) -> dict:
    path = MARKET_DIR / f"{symbol}.sqlite"
    frame = load_sqlite_daily(symbol)
    quality = quality_report(frame, symbol)
    conn = sqlite3.connect(path)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        weekend = int(
            conn.execute(
                "SELECT COUNT(*) FROM candles WHERE timeframe='D' AND strftime('%w', ts) IN ('0','6')"
            ).fetchone()[0]
        )
    finally:
        conn.close()
    return {
        "symbol": symbol,
        "loaded": True,
        "calculated": False,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": file_sha256(path),
        "bars": int(len(frame)),
        "start": str(frame.index[0].date()),
        "end": str(frame.index[-1].date()),
        "weekend_daily_bars": weekend,
        "volume_usable": quality["volume_usable"],
        "volume_zero_bars": quality["volume_zero_bars"],
        "unit": "POINT" if symbol in {"IMOEX2", "IMOEXF"} else "RUB",
        "quality": quality,
        "meta": meta,
        "note": "Загрузка базы не означает проведённое исследование.",
    }


def main() -> None:
    require_original_rules()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [inventory_one(symbol) for symbol in TICKERS]
    payload = {
        "retrieved": "2026-12-19",
        "instruments": rows,
        "imoexf_start_expected": "2023-11-14",
        "t_start_expected": "2019-10-28",
        "imoexf_start_ok": next(item["start"] == "2023-11-14" for item in rows if item["symbol"] == "IMOEXF"),
        "t_start_ok": next(item["start"] == "2019-10-28" for item in rows if item["symbol"] == "T"),
    }
    path = OUT / "market_snapshots.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
    print("IMOEXF", payload["imoexf_start_ok"], "T", payload["t_start_ok"], "n", len(rows))


if __name__ == "__main__":
    main()
