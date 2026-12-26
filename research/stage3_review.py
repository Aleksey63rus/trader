"""Воспроизводимые дневные контрольные срезы этапа 3. Только локальные копии."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import pandas as pd

from analysis import analysis_cache_v2 as cache
from analysis.chart_history import degree_for_timeframe
from analysis.contour import ACTIVE_SYMBOLS
from analysis.count_engine import LAST_SEARCH, prepare_search, publish_from_search
from analysis.data_fingerprint import data_slice_id
from analysis.history import bad_ohlc_dates, market_db_path
from analysis.market_periods import calendar_weeks, closed_daily
from analysis.ohlcv_snapshot import read_timeframe
from analysis.versions import current_versions

ROOT = Path(__file__).resolve().parents[1]
DAYS = ("06-03", "06-10", "06-19", "06-21", "07-20", "07-26", "07-27", "10-15", "11-20", "12-25")
DATES = tuple("2026-" + day for day in DAYS)
SYMBOLS = ("SBER", "GAZP", "IMOEX2")
FIELDS = ["open", "high", "low", "close", "volume"]


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def preserve(path, value):
    """Повторная проверка не перезаписывает ранее собранные свидетельства."""
    data = encode(value)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Запись уже существует и отличается: {path}") from None


def engine_id():
    h = hashlib.sha256()
    for path in [ROOT / "config.py", *sorted((ROOT / "analysis").glob("*.py"))]:
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def freeze(folder):
    if set(SYMBOLS) != set(ACTIVE_SYMBOLS):
        raise ValueError("Изменён список первого контура")
    folder.mkdir(parents=True, exist_ok=False)
    meta = {"dates": DATES, "versions": current_versions(), "code": engine_id(), "markets": {}}
    for symbol in SYMBOLS:
        daily = closed_daily(read_timeframe(market_db_path(symbol), "D"), as_of=DATES[-1])
        if daily.empty or not daily.index.is_monotonic_increasing or not daily.index.is_unique:
            raise ValueError(f"{symbol}: нарушен порядок дат")
        if daily.index[-1] != pd.Timestamp(DATES[-1]):
            raise ValueError(f"{symbol}: нет последнего контрольного дня")
        rows = [[str(t.date()), *map(float, values)] for t, *values in daily[FIELDS].itertuples(name=None)]
        sources = daily["source"].fillna("unknown").astype(str)
        payload = {"symbol": symbol, "rows": rows, "sources": sources.tolist()}
        meta["markets"][symbol] = {
            "sha256": digest(payload), "ohlcv": data_slice_id(daily), "bars": len(daily),
            "first": rows[0][0], "last": rows[-1][0], "bad": bad_ohlc_dates(daily),
            "weekends": int((daily.index.day_of_week >= 5).sum()),
            "sources": {k: int(v) for k, v in sources.value_counts().items()},
            "other_sources": [str(t.date()) for t in daily.index[sources != "ISS candles interval 24"]],
        }
        (folder / f"{symbol}.json").write_bytes(encode(payload))
    (folder / "manifest.json").write_bytes(encode(meta))


def load_input(folder, symbol):
    meta = json.loads((folder / "manifest.json").read_bytes())
    if meta["code"] != engine_id() or meta["versions"] != current_versions() or meta["dates"] != list(DATES):
        raise ValueError("Для этой версии расчёта нужен другой каталог срезов")
    payload = json.loads((folder / f"{symbol}.json").read_bytes())
    info = meta["markets"][symbol]
    if symbol != payload["symbol"] or digest(payload) != info["sha256"]:
        raise ValueError("Нарушена целостность снимка")
    frame = pd.DataFrame(payload["rows"], columns=["ts", *FIELDS])
    frame["ts"] = pd.to_datetime(frame["ts"])
    frame = frame.set_index("ts")
    if data_slice_id(frame) != info["ohlcv"]:
        raise ValueError("Снимок OHLCV не восстановлен")
    return frame, meta


def inputs(history, symbol, day, code):
    at = pd.Timestamp(day) + pd.Timedelta(days=1)
    prefix = closed_daily(history, now=at).copy()
    weekly = calendar_weeks(prefix, cutoff=at)
    if prefix.empty or weekly.empty or weekly.index[-1] + pd.Timedelta(days=1) > at:
        raise ValueError("Некорректная граница периода")
    stamp = {"symbol": symbol, "day": day, "as_of_msk": str(at), "bars": len(prefix),
             "last": str(prefix.index[-1].date()), "weekly": len(weekly),
             "week_end": str(weekly.index[-1].date()), "daily_sha256": data_slice_id(prefix),
             "weekly_sha256": data_slice_id(weekly), "code": code, "versions": current_versions()}
    return prefix, weekly, stamp


def calculate(prefix, weekly, stamp):
    prepared = prepare_search(prefix, symbol=stamp["symbol"], timeframe="D", degree=degree_for_timeframe("D"),
                              htf_df=weekly, htf_timeframe="W", htf_degree=degree_for_timeframe("W"),
                              htf_asof=pd.Timestamp(stamp["as_of_msk"]), use_cache=False)
    counts = publish_from_search(prepared)
    report = deepcopy(LAST_SEARCH)
    for key in ("elapsed_ms", "search_ms"):
        report.pop(key, None)
    return {"counts": counts, "found": prepared["found"], "higher_count": prepared["htf_count"],
            "extra": {"stamp": stamp, "report": report}}


def result_hash(result):
    higher = result["higher_count"]
    return digest({"counts": [c.to_dict() for c in result["counts"]],
                   "found": [c.to_dict() for c in result["found"]],
                   "higher": None if higher is None else higher.to_dict(), "extra": result["extra"]})


def baseline(job):
    folder, symbol, day = job
    history, meta = load_input(folder, symbol)
    prefix, weekly, stamp = inputs(history, symbol, day, meta["code"])
    key = digest(stamp)
    cache.CACHE_DIR = folder / "cache"
    result = cache.load_cached_analysis(key)
    if result is None:
        result = calculate(prefix, weekly, stamp)
        cache.save_cached_analysis(key, result)
    loaded = cache.load_cached_analysis(key)
    if loaded is None or result_hash(loaded) != result_hash(result):
        raise ValueError(f"Контроль кэша не прошёл {symbol} {day}")
    return symbol, day, len(prefix), len(result["found"]), result["counts"][0].pattern


def perturb(history, day):
    changed = history.copy()
    future = changed.index > pd.Timestamp(day)
    changed.loc[future, FIELDS] *= 1.15
    changed.loc[history.index[-1] + pd.Timedelta(days=1)] = history.iloc[-1] * 1.3
    return changed


def verify(job):
    folder, symbol, day = job
    history, meta = load_input(folder, symbol)
    prefix, weekly, stamp = inputs(history, symbol, day, meta["code"])
    changed = perturb(history, day)
    p, w, again = inputs(changed, symbol, day, meta["code"])
    if stamp != again or not prefix.equals(p) or not weekly.equals(w):
        raise ValueError(f"Утечка из будущего {symbol} {day}")
    key = digest(stamp)
    cache.CACHE_DIR = folder / "cache"
    loaded = cache.load_cached_analysis(key)
    if loaded is None or loaded["extra"]["stamp"] != stamp:
        raise ValueError(f"Нет исходного расчёта {symbol} {day}")
    reference = result_hash(loaded)
    del loaded
    fresh = result_hash(calculate(p, w, again))
    if reference != fresh:
        raise ValueError(f"Расхождение {symbol} {day} {reference} {fresh}")
    receipt = {"key": key, "cached": reference, "repeated": fresh, "future_changed": len(changed) - len(p)}
    preserve(folder / "checks" / f"{symbol}_{day}.json", receipt)
    return symbol, day, fresh[:12]


def read_verified(folder, symbol, day):
    history, meta = load_input(folder, symbol)
    prefix, _, stamp = inputs(history, symbol, day, meta["code"])
    key = digest(stamp)
    receipt = json.loads((folder / "checks" / f"{symbol}_{day}.json").read_bytes())
    cache.CACHE_DIR = folder / "cache"
    loaded = cache.load_cached_analysis(key)
    if (loaded is None or receipt["key"] != key or receipt["cached"] != receipt["repeated"]
            or result_hash(loaded) != receipt["cached"] or loaded["extra"]["stamp"] != stamp):
        raise ValueError("Повторный расчёт не подтверждён")
    return history, prefix, loaded, receipt, meta


def links(job):
    from research.stage3_links import trace
    folder, symbol, day = job
    history, prefix, result, receipt, meta = read_verified(folder, symbol, day)
    path = folder / "links" / f"{symbol}_{day}.json"
    first = trace(result["counts"][0], result["found"], prefix, symbol)
    other = cache.load_cached_analysis(receipt["key"])
    changed, _, _ = inputs(perturb(history, day), symbol, day, meta["code"])
    second = trace(other["counts"][0], other["found"], changed, symbol)
    if digest(first) != digest(second):
        raise ValueError(f"Историческая цепочка изменилась {symbol} {day}")
    preserve(path, {"audit": receipt, "trace": first, "repeat_sha256": digest(second)})
    return symbol, day, first["edge"], first["stop"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "baseline", "verify", "links"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.folder)
        return
    jobs = [(args.folder, s, d) for d in DATES for s in SYMBOLS]
    if args.action in ("verify", "links"):
        (args.folder / ("checks" if args.action == "verify" else "links")).mkdir(exist_ok=True)
        jobs = [(args.folder, s, d) for s in ("GAZP", "IMOEX2", "SBER") for d in DATES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map({"verify": verify, "baseline": baseline, "links": links}[args.action], jobs):
            print(*row, flush=True)


if __name__ == "__main__":
    main()
