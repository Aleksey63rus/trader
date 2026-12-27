"""Одна неизменная сводка по семи интервалам поверх расчётов рабочего графика."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pandas as pd
from fastapi import HTTPException

from analysis.analysis_cache_v2 import load_cached_analysis
from analysis.data_fingerprint import data_slice_id
from analysis.derived_periods import source_token
from analysis.history import bad_ohlc_dates, market_db_path
from analysis.market_periods import intraday_cutoff, moscow_now
from analysis.models import WaveCount
from analysis.search_explain import explain_search
from analysis.search_trace import rank_id
from analysis.versions import current_versions
from analysis.wavebook.logic import FRAMES, POLICY, closes, describe, digest, eligible, ladder, paths
from analysis.wavebook.probe import inspect_structure
from web.routers import charts
from web.wave_review import _in_slice, reviewed_chains


def revision():
    roots = (Path(__file__).parent, Path(__file__).parents[1] / "analysis" / "wavebook")
    sources = [roots[0] / name for name in ("wave_book.py", "wave_review.py", "wave_trials.py")]
    sources.extend(sorted(roots[1].glob("*.py")))
    return digest([charts._ANALYSIS_CODE_FINGERPRINT, *[p.read_text(encoding="utf-8") for p in sources]])


REVISION = revision()


def checked_history(frame, tf, cutoff):
    if (frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or closes(frame, -1, tf) > cutoff):
        raise ValueError("Нет согласованного ряда закрытых свечей")
    if "confirmed_at" in frame:
        confirmations = pd.to_datetime(frame.confirmed_at)
        if (confirmations.isna().any() or (confirmations > cutoff).any()
                or (confirmations <= frame.index).any() or not confirmations.is_monotonic_increasing):
            raise ValueError("Неверный момент закрытия свечи")


def candles(frame, start):
    return [[str(t), *map(float, row)] for t, *row in
            frame[["open", "high", "low", "close"]].iloc[start:].itertuples(name=None)]


def build_layer(symbol, tf, frame, result, report, view, cutoff):
    checked_history(frame, tf, cutoff)
    pool = [m for m in result["counts"] if eligible(m)]
    checked = [WaveCount(**row) for row in report.get("accepted_before_context", [])]
    visible = {rank_id(m) for m in pool}
    other = [m for m in checked if eligible(m) and rank_id(m) not in visible]
    if any(m.symbol != symbol or m.timeframe != tf or not _in_slice(m, frame) for m in pool + other):
        raise ValueError("Не совпали инструмент, таймфрейм или опорные точки")
    positions = report.get("rank_preliminary", {})
    if pool and (report.get("rank_final_steps") or [{}])[-1].get("order") != [rank_id(m) for m in pool]:
        raise ValueError("Порядок не соответствует рабочему расчёту")
    def card(m):
        return describe(m, frame, positions.get(rank_id(m), {}).get("position"))

    models, alternatives = list(map(card, pool)), list(map(card, other))
    chains = reviewed_chains(pool, result["found"], history=frame, symbol=symbol, timeframe=tf,
                             display_left=None) if pool else []
    for m, chain in zip(models, chains, strict=True):
        m["before"] = [card(item) for item in chain]
        first = (m["before"] or [m])[-1]["points"][0]
        m["edge"] = first["time"]
        m["stop"] = chain.stop or ("Начало доступного ряда" if first["index"] == 0 else
                                  "Достигнут предел 16 звеньев" if len(chain) >= 16 else
                                  "Более раннее звено в пределах поиска не найдено")
    bad = bad_ohlc_dates(frame)
    inherited = int(frame.bad_source_bars.sum()) if "bad_source_bars" in frame else 0
    incomplete = sum(frame.shortened) if "shortened" in frame else 0
    warnings = [str(frame.attrs[k]) for k in ("source_tail_warning", "derived_warning") if frame.attrs.get(k)]
    if bad:
        warnings.append("Нарушения цен OHLC на датах " + ", ".join(dict.fromkeys(bad)))
    if inherited:
        warnings.append(f"Противоречивых исходных свечей в агрегатах {inherited}")
    if "source" in frame:
        rebuilt = frame.index[frame.source.astype(str).str.startswith("built from 1H")]
        if len(rebuilt):
            warnings.append("Собрано из часовых свечей " + ", ".join(str(t.date()) for t in rebuilt))
    events, exclusions = paths(pool, frame)
    reserve, reserve_excluded = paths(other, frame)
    diagnostics = explain_search(report, result["counts"])
    restricted = any(report.get(k) for k in ("swing_window_hit", "skip_limit_hit", "inspect_limit_hit",
                                             "correction_skip_limit_hit", "diagonal_skip_limit_hit", "unchecked_count"))
    ids = [q["points"][0]["index"] for q in models + alternatives]
    ids.extend(link["points"][0]["index"] for m in models for link in m["before"])
    left = max(0, min([len(frame)-200, *ids]) - 10)
    return {"tf": tf, "slice": data_slice_id(frame), "analysis": view, "bars": len(frame),
            "first": str(frame.index[0]), "last": str(frame.index[-1]), "closed": str(closes(frame, -1, tf)),
            "close": float(frame.close.iloc[-1]), "left": left, "candles": candles(frame, left),
            "bad": bool(bad or inherited or frame.attrs.get("source_tail_warning")), "warnings": warnings,
            "short": int(incomplete), "models": models, "alternatives": alternatives,
            "search": {"status": "not_found" if not models else "limited" if restricted else "complete",
                       "reason": report.get("outcome"), "eligible": report.get("eligible_count", 0),
                       "unchecked": report.get("unchecked_count", 0), "checked": len(positions),
                       "swings": report.get("max_search_swings"), "skip": report.get("max_skip_pivots"),
                       "rank": diagnostics.get("rank_lines", []), "summary": diagnostics.get("summary", ""),
                       "rejected": diagnostics.get("rejected", [])},
            "paths": events, "excluded": exclusions, "reserve": reserve,
            "reserveExcluded": reserve_excluded}


def read_layer(symbol, tf, day, cutoff):
    try:
        history, _ = charts._load(symbol, tf, day)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        return None, {"tf": tf, "bars": 0, "models": [], "alternatives": [], "bad": True,
                      "warnings": [str(exc.detail)], "paths": [], "excluded": []}
    higher = charts._higher_timeframe(symbol, tf, history)
    key = charts._analysis_key(symbol, tf, history, higher=higher)
    result = charts.job_status(key).get("result") or load_cached_analysis(key)
    if result is None:
        charts.analyze_chart(symbol, history, tf)
        result = charts.job_status(key).get("result")
    if result is None:
        raise ValueError("Расчёт ещё не готов")
    report = result["extra"].get("_search_report") or {}
    view = charts._analysis_view_id(symbol, tf, history, higher)
    return history, build_layer(symbol, tf, history, result, report, view, cutoff)


def collect(symbol, day=None, progress=None):
    symbol = charts._require_working_symbol(symbol)
    now = moscow_now()
    if day is not None and pd.Timestamp(day).normalize() >= now.normalize():
        raise ValueError("Для воспроизведения выберите завершённую дату")
    cutoff = intraday_cutoff(day, now=now)
    path = market_db_path(symbol)
    initial = source_token(path)
    layers, frames = {}, {}
    for tf in FRAMES:
        t = perf_counter()
        frames[tf], layers[tf] = read_layer(symbol, tf, day, cutoff)
        if progress:
            progress(tf, round(perf_counter()-t, 3))
    if not any(layer["bars"] for layer in layers.values()):
        raise ValueError("На выбранную дату нет данных")
    book = {"symbol": symbol, "day": day, "mode": "replay" if day else "map",
            "asOf": day or max(q["last"] for q in layers.values() if q["bars"])[:10],
            "policy": POLICY, "versions": current_versions(), "revision": REVISION,
            "layers": layers, "relations": ladder(layers)}
    inspect_structure(book["relations"], layers, frames)
    if (initial != source_token(path) or (day is None and now.floor("h") != moscow_now().floor("h"))):
        raise ValueError("Во время расчёта изменился источник или час. Заново загрузите срез.")
    book["fingerprint"] = digest(book)
    return book, frames
