"""Исследование рабочего способа на 23 инструментах. Исходный этап E не переписывает."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.data_fingerprint import data_slice_id
from analysis.history import HORIZON_BARS, WARMUP_BARS, load_sqlite_daily, quality_report, snapshot_id, market_db_path
from analysis.indicators import calc_atr
from analysis.research_e import advance_active, analyze_prefix, evaluate_episode, freeze_hypothesis, hypotheses_for_mode, summarize
from config import ATR_PERIOD, RULES_VERSION
from research.archive_guard import require_archive_write, require_original_rules

TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)

ORIGINAL_OUT = ROOT / "research" / "stage_e1" / "markets"
OUT = ORIGINAL_OUT
SHORT_FIRST = (
    "X5", "OZPH", "YDEX", "VSEH", "DELI", "IMOEXF", "GEMC", "OZON", "SMLT", "IMOEX2",
    "T", "KAZT", "ABRD", "SAGO", "MTLR", "SBER", "TGKA", "MGNT", "NVTK", "ROSN",
    "NLMK", "GAZP", "LKOH",
)


def _settings() -> dict:
    return {
        "horizon_bars": HORIZON_BARS,
        "warmup_bars": WARMUP_BARS,
        "timeframe": "D",
        "rules_version": RULES_VERSION,
        "rank_working": "score",
        "mtf": True,
        "protocol": "docs/STAGE_E1_PROTOCOL.md",
        "experiment": "working_mtf",
    }


def _day_payload(frame: pd.DataFrame, idx: int, symbol: str, snapshot: str, settings: dict, atr: float | None) -> dict:
    formed_at = str(frame.index[idx])
    close = float(frame["close"].iloc[idx])
    prepared = analyze_prefix(frame, idx, symbol, mtf=True, use_cache=True)
    counts = hypotheses_for_mode(prepared, "score")
    rows = []
    if not counts or counts[0].status == "unlabeled":
        rows.append(
            {
                "identity": (symbol, "E5", "unlabeled"),
                "kind": "unlabeled",
                "formed_at": formed_at,
                "formed_idx": idx,
                "role": "primary",
                "observations": 1,
                "last_seen": formed_at,
                "pattern": "unlabeled",
                "direction": "UP",
                "current_wave": "unknown",
                "symbol": symbol,
            }
        )
    else:
        for count in counts:
            frozen = freeze_hypothesis(count, formed_at=formed_at, formed_idx=idx, close=close)
            frozen["experiment"] = "E5"
            frozen["data_snapshot_id"] = snapshot
            frozen["settings"] = settings
            frozen["atr"] = atr
            frozen["identity"] = list(frozen["identity"])
            rows.append(frozen)
    return {"idx": idx, "formed_at": formed_at, "rows": rows}


_WORKER_FRAME = None
_WORKER_SYMBOL = ""
_WORKER_SNAPSHOT = ""
_WORKER_SETTINGS: dict = {}
_WORKER_ATR = None


def _init_worker(symbol: str, snapshot: str, settings: dict) -> None:
    global _WORKER_FRAME, _WORKER_SYMBOL, _WORKER_SNAPSHOT, _WORKER_SETTINGS, _WORKER_ATR
    _WORKER_FRAME = load_sqlite_daily(symbol)
    _WORKER_SYMBOL = symbol
    _WORKER_SNAPSHOT = snapshot
    _WORKER_SETTINGS = settings
    _WORKER_ATR = calc_atr(_WORKER_FRAME.reset_index(drop=True), ATR_PERIOD)


def _worker(idx: int) -> dict:
    atr = None
    if _WORKER_ATR is not None and pd.notna(_WORKER_ATR.iloc[idx]):
        atr = float(_WORKER_ATR.iloc[idx])
    return _day_payload(_WORKER_FRAME, idx, _WORKER_SYMBOL, _WORKER_SNAPSHOT, _WORKER_SETTINGS, atr)


def _restore(row: dict) -> dict:
    ident = row.get("identity")
    if isinstance(ident, list):
        row["identity"] = tuple(_freeze(item) for item in ident)
    return row


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def run_symbol(symbol: str, *, workers: int) -> dict:
    frame = load_sqlite_daily(symbol)
    path = market_db_path(symbol)
    snapshot = snapshot_id(path)
    settings = _settings()
    settings["retrieved"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start = WARMUP_BARS
    last = len(frame) - 1
    started = time.perf_counter()
    indexes = list(range(start, last + 1))
    if workers <= 1:
        _init_worker(symbol, snapshot, settings)
        days = [_worker(idx) for idx in indexes]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(symbol, snapshot, settings),
        ) as pool:
            days = list(pool.map(_worker, indexes, chunksize=2))
    days.sort(key=lambda item: item["idx"])
    observations = []
    active = {}
    for day in days:
        restored = [_restore(dict(row)) for row in day["rows"]]
        active = advance_active(observations, active, restored)
    evaluated = [evaluate_episode(frame, item) for item in observations]
    summary = summarize(
        evaluated,
        len(indexes),
        sum(item["observations"] for item in evaluated if item["kind"] == "unlabeled"),
    )
    return {
        "symbol": symbol,
        "snapshot": snapshot,
        "daily_data_sha256": data_slice_id(frame),
        "quality": quality_report(frame, symbol),
        "summary": summary,
        "settings": settings,
        "calendar": [str(stamp)[:10] for stamp in frame.index],
        "episodes": evaluated,
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "bars": int(len(frame)),
        "analyzed_bars": len(indexes),
        "start": str(frame.index[0].date()),
        "end": str(frame.index[-1].date()),
    }


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and pd.isna(value):
        return None
    return value


def record_matching_daily_digests() -> list[str]:
    """Записывает отпечаток дневного ряда, если файл базы всё ещё совпадает с исследованием.

    Расхождение хеша файла само по себе не доказывает, что дневные свечи прежние.
    Такой журнал остаётся без отпечатка и не получает дату выпуска.
    """
    require_original_rules()
    updated = []
    for path in sorted(OUT.glob("*_summary.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        symbol = meta.get("symbol") or path.name.removesuffix("_summary.json")
        try:
            frame = load_sqlite_daily(symbol)
            live = snapshot_id(market_db_path(symbol))
        except (OSError, ValueError, FileNotFoundError):
            continue
        digest = data_slice_id(frame)
        calendar = [str(stamp)[:10] for stamp in frame.index]
        if (meta.get("snapshot") != live or meta.get("calendar") != calendar
                or meta.get("quality", {}).get("bad_ohlc") != 0):
            continue
        if meta.get("daily_data_sha256") == digest:
            continue
        ordered = {}
        for key, value in meta.items():
            if key == "daily_data_sha256":
                continue
            ordered[key] = value
            if key == "snapshot":
                ordered["daily_data_sha256"] = digest
        if "daily_data_sha256" not in ordered:
            ordered["daily_data_sha256"] = digest
        path.write_text(json.dumps(_json_ready(ordered), ensure_ascii=False, indent=2), encoding="utf-8")
        updated.append(symbol)
    return updated


def save_result(result: dict) -> None:
    require_archive_write(OUT, ORIGINAL_OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    symbol = result["symbol"]
    summary = {key: result[key] for key in result if key != "episodes"}
    (OUT / f"{symbol}_summary.json").write_text(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / f"{symbol}_episodes.json").write_text(
        json.dumps(_json_ready({"E5": result["episodes"]}), ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(SHORT_FIRST))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=str(ORIGINAL_OUT))
    args = parser.parse_args()
    OUT = Path(args.out)
    require_archive_write(OUT, ORIGINAL_OUT)
    if args.force and OUT.resolve() == ORIGINAL_OUT.resolve():
        raise SystemExit("Исходный архив E.1 не перезаписывается.")
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for symbol in [item.strip() for item in args.symbols.split(",") if item.strip()]:
        if symbol not in TICKERS:
            raise SystemExit(f"неизвестный тикер {symbol}")
        summary_path = OUT / f"{symbol}_summary.json"
        if summary_path.exists() and not args.force:
            print(symbol, "уже посчитан")
            reports.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        result = run_symbol(symbol, workers=args.workers)
        save_result(result)
        reports.append({key: result[key] for key in result if key != "episodes"})
        print(symbol, "elapsed", result["elapsed_sec"], "episodes", len(result["episodes"]), "bars", result["bars"])
    (OUT / "run.json").write_text(json.dumps(_json_ready(reports), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
