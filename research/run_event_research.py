"""Создать новый журнал сценариев без срока по одному неизменному дневному срезу.

Пример: python -m research.run_event_research X5 --workers 1
Ранее записанные результаты E/E.1 не изменяются.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.data_fingerprint import data_slice_id
from analysis.count_engine import prepare_search
from analysis.event_research import code_fingerprint, publish_research
from analysis.history import ROOT, WARMUP_BARS, market_db_path, normalize_symbol, quality_report
from analysis.market_periods import calendar_weeks, closed_daily
from analysis.ohlcv_snapshot import read_timeframe
from analysis.research_e import advance_active, freeze_hypothesis, hypotheses_for_mode
from analysis.scenario_timeline import LIVE_POLICY
from config import RULES_VERSION

_FRAME = None
_SYMBOL = ""
_SNAPSHOT = ""


def analyze_prefix(frame: pd.DataFrame, idx: int, symbol: str, *, mtf: bool, use_cache: bool = True) -> dict:
    """Новый журнал использует календарную неделю; архив E/E.1 не меняется."""
    prefix = frame.iloc[:idx + 1]
    weekly = calendar_weeks(prefix) if mtf else None
    return prepare_search(prefix, symbol=symbol, timeframe="D", htf_df=weekly, use_cache=use_cache)


def _init_worker(frame: pd.DataFrame, symbol: str, snapshot: str, digest: str) -> None:
    global _FRAME, _SYMBOL, _SNAPSHOT
    if data_slice_id(frame) != digest:
        raise ValueError("Рабочий процесс получил другой дневной срез.")
    _FRAME, _SYMBOL, _SNAPSHOT = frame, symbol, snapshot


def _day(index: int) -> list[dict]:
    frame, symbol = _FRAME, _SYMBOL
    stamp = str(frame.index[index])
    prepared = analyze_prefix(frame, index, symbol, mtf=True, use_cache=True)
    counts = hypotheses_for_mode(prepared, "score")
    if not counts or counts[0].status == "unlabeled":
        return [{"identity": (symbol, "E5", "unlabeled"), "kind": "unlabeled",
                 "formed_at": stamp, "formed_idx": index, "role": "primary", "observations": 1,
                 "last_seen": stamp, "pattern": "unlabeled", "direction": "UP",
                 "current_wave": "unknown", "symbol": symbol}]
    rows = []
    for count in counts:
        item = freeze_hypothesis(count, formed_at=stamp, formed_idx=index, close=float(frame.close.iloc[index]))
        item.update(experiment="E5", data_snapshot_id=_SNAPSHOT, horizon_bars=None)
        rows.append(item)
    return rows


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value)
    return value


def run_symbol(symbol: str, *, workers: int = 1) -> Path:
    symbol = normalize_symbol(symbol)
    if workers < 1 or workers > 16:
        raise ValueError("Число рабочих процессов должно быть от 1 до 16.")
    frame = closed_daily(read_timeframe(market_db_path(symbol), "D"))
    if len(frame) <= WARMUP_BARS or quality_report(frame, symbol)["bad_ohlc"]:
        raise ValueError("Недостаточно качественных дневных свечей.")
    fingerprint = data_slice_id(frame)
    snapshot = f"{symbol}:D:{fingerprint[:16]}:{RULES_VERSION}"
    code_before = code_fingerprint()
    episodes, active = [], {}
    indexes = range(WARMUP_BARS, len(frame))
    if workers == 1:
        _init_worker(frame, symbol, snapshot, fingerprint)
        days = map(_day, indexes)
        for rows in days:
            active = advance_active(episodes, active, rows)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(frame, symbol, snapshot, fingerprint)) as pool:
            for rows in pool.map(_day, indexes, chunksize=2):
                active = advance_active(episodes, active, rows)
    if code_fingerprint() != code_before:
        raise RuntimeError("Исходный код изменился во время расчёта; результаты не опубликованы.")
    return publish_research(symbol, frame, _json_ready(episodes), code_sha256=code_before)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for symbol in args.symbols:
        path = run_symbol(symbol, workers=args.workers)
        print(f"{symbol.upper()}: {LIVE_POLICY}, {path}", flush=True)


if __name__ == "__main__":
    main()
