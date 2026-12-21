"""Диагностика отбора до контекста на сохранённых данных; не меняет рабочую методику."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import islice
from pathlib import Path

import pandas as pd

from analysis.count_engine import (
    _INSPECT_CAP, _apply_context, _refresh_structure, clear_htf_cache, prepare_search, publish_from_search,
    publish_hypotheses,
)
from analysis.data_fingerprint import data_slice_id
from analysis.event_research import code_fingerprint
from analysis.impulse_te import rank_counts, select_hypotheses
from analysis.market_periods import calendar_weeks
from analysis.scenario_panel import build_scenario_panel
from analysis.te_checklist import apply_checklist
from config import MAX_HYPOTHESES, RULES_VERSION
from research.compare_fib_cluster_revision import wave_identity


def _summary(count) -> dict:
    return {
        "pattern": count.pattern,
        "status": count.status,
        "wave": count.current_wave,
        "direction": count.direction,
        "score": count.score,
        "coverage": count.score_coverage,
        "last_point": str(count.points[-1]["timestamp"])[:10] if count.points else None,
        "structure_confirmed": count.structure_confirmed,
    }


def _calculate(job: tuple) -> tuple[str, dict]:
    path, symbol, end, digest, weekly_count, weekly_digest = job
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        frame = pd.read_sql_query(
            "SELECT ts,open,high,low,close,volume,value,source FROM daily WHERE symbol=? ORDER BY ts",
            db, params=(symbol,), parse_dates=["ts"], index_col="ts",
        )
    if frame.empty or str(frame.index[-1].date()) != end or data_slice_id(frame) != digest:
        raise ValueError(f"{symbol}: дневной срез отличается от снимка")
    weekly = calendar_weeks(frame)
    if len(weekly) != weekly_count or (None if weekly.empty else data_slice_id(weekly)) != weekly_digest:
        raise ValueError(f"{symbol}: недельный срез отличается от снимка")
    clear_htf_cache()
    started = time.perf_counter()
    prepared = prepare_search(frame, symbol=symbol, timeframe="D", degree="intermediate",
                              htf_df=None if weekly.empty else weekly, use_cache=False)
    if prepared is None:
        raise ValueError(f"{symbol}: поиск недоступен")
    search_time = time.perf_counter() - started
    started = time.perf_counter()
    current = publish_from_search(prepared)
    current_time = time.perf_counter() - started

    # Это диагностический вариант: сначала оценить до 12 допущенных кандидатов,
    # затем применить тот же контекст и те же веса. В работающий поиск не внедрён.
    started = time.perf_counter()
    found = deepcopy(prepared["found"])
    # Подтверждение структуры и контекст используют тот же RangeIndex,
    # что и рабочий поиск; DatetimeIndex сохраняется для исходной панели.
    rank_frame = prepared["frame"]
    last_price = float(rank_frame["close"].iloc[-1])
    ranked = rank_counts(found, last_price=last_price)
    eligible = [item for item in ranked if item.pattern not in {"combination_candidate", "complex_zigzag"}
                and not item.overlap_exception and item.status in {"complete", "developing"}]
    first_developing = next((i for i, item in enumerate(eligible, 1) if item.status == "developing"), None)
    first_five = islice(((i, item) for i, item in enumerate(eligible, 1) if item.status == "developing"), 5)
    developing_sample = [(i, deepcopy(item)) for i, item in first_five]
    report: dict = {}
    shortlisted = publish_hypotheses(ranked, prepared["fine"], rank_frame, prepared["atr"],
                                     last_price=last_price, limit=_INSPECT_CAP, report=report)
    for count in shortlisted:
        _apply_context(count, rank_frame, prepared["fine"], prepared["htf_count"])
    wider = select_hypotheses(rank_counts(shortlisted, last_price=last_price), limit=MAX_HYPOTHESES)
    wider_time = time.perf_counter() - started
    snapshot = f"{symbol}:D:{digest[:16]}:{RULES_VERSION}"
    panel = build_scenario_panel(symbol=symbol, frame=frame, counts=wider, snapshot=snapshot,
                                 weekly_bars=len(weekly))
    if panel["horizon"] is not None or any(
        item.get("estimate") is not None or item.get("horizon") is not None for item in panel["scenarios"]
    ):
        raise ValueError(f"{symbol}: неожиданная оценка вероятности или срок")
    current_ids = [wave_identity(count.to_dict()) for count in current]
    wider_ids = [wave_identity(count.to_dict()) for count in wider]
    # Небольшая диагностическая выборка формирующихся кандидатов вне первых
    # позиций. Наличие здесь не делает их рабочим прогнозом или приоритетным счётом.
    developing_examples = []
    for rank, candidate in developing_sample:
        _refresh_structure(candidate, prepared["fine"], rank_frame, prepared["atr"])
        apply_checklist(candidate)
        scenario = None
        if candidate.status == "developing" and candidate.checklist_verdict != "fail":
            _apply_context(candidate, rank_frame, prepared["fine"], prepared["htf_count"])
            candidate.role = "primary"
            candidate_panel = build_scenario_panel(symbol=symbol, frame=frame, counts=[candidate], snapshot=snapshot,
                                                   weekly_bars=len(weekly))
            if candidate_panel["horizon"] is not None or any(
                item.get("estimate") is not None or item.get("horizon") is not None
                for item in candidate_panel["scenarios"]
            ):
                raise ValueError(f"{symbol}: неожиданная оценка вероятности или срок в проверке")
            if candidate_panel["scenarios"]:
                s = candidate_panel["scenarios"][0]
                scenario = {key: s.get(key) for key in ("status", "wave", "direction", "target", "cancel")}
        developing_examples.append({"initial_rank": rank, "after_confirmation": _summary(candidate),
                                    "checklist": candidate.checklist_verdict, "scenario": scenario})
    return symbol, {
        "symbol": symbol,
        "as_of": str(frame.index[-1].date()),
        "source_sha256": digest,
        "found": len(found),
        "found_developing": sum(item.status == "developing" for item in found),
        "eligible_before_confirmation": len(eligible),
        "first_developing_initial_rank": first_developing,
        "inspected": report.get("inspected"),
        "inspect_cap": report.get("inspect_cap"),
        "inspect_limit_hit": report.get("inspect_limit_hit"),
        "eligible_not_inspected": max(0, len(eligible) - int(report.get("inspected", 0))),
        "shortlisted": len(shortlisted),
        "shortlisted_developing": sum(item.status == "developing" for item in shortlisted),
        "current": [_summary(count) for count in current],
        "wider": [_summary(count) for count in wider],
        "changed_primary": (current_ids[0] if current_ids else None) != (wider_ids[0] if wider_ids else None),
        "changed_selection": current_ids != wider_ids,
        "hypothetical_scenarios": [{key: item.get(key) for key in ("status", "wave", "direction", "target", "cancel")}
                                   for item in panel["scenarios"]],
        "developing_examples": developing_examples,
        "seconds": {"search": search_time, "current_selection": current_time, "wider_selection": wider_time},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--symbols", default="X5,SBER,IMOEXF")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    if (not snapshot.is_file() or output.exists() or snapshot == output or not symbols or
            len(set(symbols)) != len(symbols) or not 1 <= args.workers <= 8):
        raise SystemExit("Нужны существующий снимок, новый файл и неповторяющиеся инструменты.")
    with snapshot.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True) as db:
        all_rows = {row[0]: row for row in db.execute(
            "SELECT m.symbol,m.end,m.ohlcv_sha256,w.bars,w.ohlcv_sha256 "
            "FROM metadata m JOIN baseline_weekly w USING(symbol)"
        )}
    if any(symbol not in all_rows for symbol in symbols):
        raise SystemExit("Для одного из инструментов в снимке нет дневного или недельного среза.")
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_calculate, (str(snapshot), *all_rows[symbol])): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol, result = future.result()
            results[symbol] = result
            print("RESULT", json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    payload = {"snapshot_sha256": digest, "rules_version": RULES_VERSION, "code_sha256": code_fingerprint(),
               "kind": "diagnostic_shortlist_not_a_forecast", "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
