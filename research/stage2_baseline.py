"""Фиксация контрольного состояния этапа 2. Только чтение, без правки баз и архивов."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ("SBER", "GAZP", "IMOEX2")
STORED = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)
FROZEN = tuple(name for name in STORED if name not in ACTIVE)
IMOEX2_BAD_DAYS = (
    "2025-07-07", "2025-07-21", "2025-08-25", "2025-09-08", "2025-11-17", "2026-03-02",
)
TE_RULE_FILES = (
    "analysis/rules_te.py",
    "analysis/impulse_te.py",
    "analysis/corrections_te.py",
    "analysis/diagonal_te.py",
    "analysis/combination_te.py",
    "analysis/te_checklist.py",
    "analysis/visible_count.py",
    "analysis/swing_detector.py",
    "analysis/count_engine.py",
)
SEARCH_MARKERS = {
    "LOOKBACK": 7,
    "FINE_LOOKBACK": 3,
    "MAX_SEARCH_SWINGS": 32,
    "MAX_SKIP_PIVOTS": 5,
    "MAX_HYPOTHESES": 3,
    "volume_weight": 0.10,
    "fib_weight": 0.30,
    "alternation_weight": 0.20,
    "channel_weight": 0.15,
    "oscillator_weight": 0.15,
    "htf_weight": 0.10,
}


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(directory: Path) -> dict:
    files = {}
    if not directory.exists():
        return {"exists": False, "files": {}, "tree_sha256": None}
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        relative = path.relative_to(directory).as_posix()
        file_hash = sha256_file(path)
        files[relative] = {"sha256": file_hash, "size": path.stat().st_size}
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update((file_hash or "").encode("ascii"))
        digest.update(b"\n")
    return {"exists": True, "file_count": len(files), "files": files, "tree_sha256": digest.hexdigest()}


def sqlite_logical(path: Path) -> dict:
    """Хэш основного файла и метаданные видимого SQLite; прошлый WAL не сохраняется."""
    if not path.is_file():
        return {"exists": False}
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        payload = {"exists": True, "size": path.stat().st_size, "sha256": sha256_file(path), "tables": {}}
        for table in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            payload["tables"][table] = int(count)
        if "candles" in tables:
            bounds = {}
            for timeframe, first, last, bars in conn.execute(
                "SELECT timeframe, MIN(ts), MAX(ts), COUNT(*) FROM candles GROUP BY timeframe ORDER BY timeframe"
            ):
                bounds[timeframe] = {"first": first, "last": last, "bars": int(bars)}
            payload["candles"] = bounds
        if "periods" in tables:
            bounds = {}
            for timeframe, first, last, bars in conn.execute(
                "SELECT timeframe, MIN(ts), MAX(ts), COUNT(*) FROM periods GROUP BY timeframe ORDER BY timeframe"
            ):
                bounds[timeframe] = {"first": first, "last": last, "bars": int(bars)}
            payload["periods"] = bounds
        return payload
    finally:
        conn.close()


def imoex2_bad_candles() -> list[dict]:
    path = ROOT / "data" / "markets" / "IMOEX2.sqlite"
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    rows = []
    try:
        for day in IMOEX2_BAD_DAYS:
            item = conn.execute(
                "SELECT ts, open, high, low, close, volume, value, source FROM candles "
                "WHERE timeframe='D' AND substr(ts,1,10)=?",
                (day,),
            ).fetchone()
            rows.append({
                "date": day,
                "ts": None if item is None else item[0],
                "open": None if item is None else item[1],
                "high": None if item is None else item[2],
                "low": None if item is None else item[3],
                "close": None if item is None else item[4],
                "volume": None if item is None else item[5],
                "value": None if item is None else item[6],
                "source": None if item is None else item[7],
            })
    finally:
        conn.close()
    return rows


def config_snapshot() -> dict:
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import config

    text = (ROOT / "config.py").read_text(encoding="utf-8")
    return {
        "RULES_VERSION": config.RULES_VERSION,
        "ARCHIVED_E_RULES_VERSION": config.ARCHIVED_E_RULES_VERSION,
        "LOOKBACK": config.LOOKBACK,
        "FINE_LOOKBACK": config.FINE_LOOKBACK,
        "MAX_SEARCH_SWINGS": config.MAX_SEARCH_SWINGS,
        "MAX_SKIP_PIVOTS": config.MAX_SKIP_PIVOTS,
        "MAX_HYPOTHESES": config.MAX_HYPOTHESES,
        "SYMBOLS": list(config.SYMBOLS),
        "config_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "expected_search": SEARCH_MARKERS,
    }


def collect() -> dict:
    frozen_markets = {name: sqlite_logical(ROOT / "data" / "markets" / f"{name}.sqlite") for name in FROZEN}
    frozen_derived = {name: sqlite_logical(ROOT / "data" / "derived_periods" / f"{name}.sqlite") for name in FROZEN}
    active_markets = {name: sqlite_logical(ROOT / "data" / "markets" / f"{name}.sqlite") for name in ACTIVE}
    return {
        "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "stage2-baseline-before-implementation",
        "active_symbols": list(ACTIVE),
        "frozen_symbols": list(FROZEN),
        "stage_e": sha256_tree(ROOT / "research" / "stage_e"),
        "stage_e1": sha256_tree(ROOT / "research" / "stage_e1"),
        "trader": sha256_tree(ROOT / "trader"),
        "te_rule_files": {name: sha256_file(ROOT / name) for name in TE_RULE_FILES},
        "config": config_snapshot(),
        "frozen_markets": frozen_markets,
        "frozen_derived": frozen_derived,
        "active_markets_before": active_markets,
        "imoex2_bad_candles": imoex2_bad_candles(),
        "research_snapshots": {
            "SBER_ISS_D.csv": sha256_file(ROOT / "data" / "research" / "SBER_ISS_D.csv"),
            "IMOEX_ISS_D.csv": sha256_file(ROOT / "data" / "research" / "IMOEX_ISS_D.csv"),
        },
    }


def main() -> None:
    report = collect()
    out = ROOT / "docs" / "ELLIOTT_STAGE2_BASELINE.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "path": str(out),
        "stage_e": report["stage_e"]["tree_sha256"],
        "stage_e1": report["stage_e1"]["tree_sha256"],
        "trader": report["trader"]["tree_sha256"],
        "frozen_markets": len(report["frozen_markets"]),
        "imoex2_bad": len(report["imoex2_bad_candles"]),
        "rules": report["config"]["RULES_VERSION"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
