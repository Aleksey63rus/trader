"""Инвентаризация 23 баз для пакета приёмки. Старые сводки не перезаписываются."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import MARKET_DIR, load_sqlite_daily, quality_report
from analysis.ohlcv_snapshot import read_timeframe, snapshot_record

TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)
OUT = ROOT / "research" / "delivery"
E1 = ROOT / "research" / "stage_e1" / "markets"


def one(symbol: str) -> dict:
    path = MARKET_DIR / f"{symbol}.sqlite"
    daily = load_sqlite_daily(symbol)
    quality = quality_report(daily, symbol)
    frames = {}
    conn = sqlite3.connect(path)
    try:
        names = [row[0] for row in conn.execute("SELECT DISTINCT timeframe FROM candles ORDER BY timeframe")]
        sources = {
            timeframe: [row[0] for row in conn.execute("SELECT DISTINCT source FROM candles WHERE timeframe=?", (timeframe,))]
            for timeframe in names
        }
    finally:
        conn.close()
    for timeframe in names:
        frame = read_timeframe(path, timeframe)
        weekend = int((frame.index.day_of_week >= 5).sum())
        frames[timeframe] = {
            "bars": int(len(frame)),
            "start": str(frame.index[0]),
            "end": str(frame.index[-1]),
            "weekend": weekend,
            "zero_volume": int((frame["volume"] <= 0).sum()),
            "sources": sources[timeframe],
            "snapshot": snapshot_record(path, symbol, timeframe, frame),
        }
    summary = E1 / f"{symbol}_summary.json"
    return {
        "symbol": symbol,
        "loaded": True,
        "quality": quality,
        "frames": frames,
        "research_e1": summary.exists(),
        "validated_probability": False,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {symbol: one(symbol) for symbol in TICKERS}
    path = OUT / "market_inventory.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, "symbols", len(report))


if __name__ == "__main__":
    main()
