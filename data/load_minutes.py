"""Дописывает в существующие базы минутные и 10-минутные свечи ISS.

Часовые и дневные ряды не пересобираются. Ряды тикеров не склеиваются.
Запрос идёт помесячно: большой параметр start у свечей ISS на длинной истории
отдаёт неполный хвост. Незавершённый день 19.12.2026 не загружается.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOADER = ROOT / "data" / "load_markets.py"
SPEC = importlib.util.spec_from_file_location("load_markets", LOADER)
load_markets = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(load_markets)


def sturdy_get(url: str, params: dict | None = None) -> dict:
    delay = 2.0
    last = None
    for attempt in range(8):
        try:
            response = load_markets.SESSION.get(url, params=params or {}, timeout=60)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(f"ISS не ответил: {url}") from last


load_markets.iss_get = sturdy_get

OUT = ROOT / "data" / "markets"
REPORT = OUT / "minutes_manifest.json"
INTERVALS = (("10M", 10), ("1M", 1))
SHORT_FIRST = (
    "X5", "OZPH", "YDEX", "VSEH", "DELI", "IMOEXF", "GEMC", "OZON", "SMLT", "IMOEX2",
    "T", "KAZT", "ABRD", "SAGO", "MTLR", "SBER", "TGKA", "MGNT", "NVTK", "ROSN",
    "NLMK", "GAZP", "LKOH",
)


def border_begin(board: dict, ticker: str, interval: int) -> str:
    url = (
        f"https://iss.moex.com/iss/engines/{board['engine']}/markets/{board['market']}"
        f"/securities/{ticker}/candleborders.json"
    )
    payload = load_markets.iss_get(url, {"iss.meta": "off"})
    columns = payload["borders"]["columns"]
    for row in payload["borders"]["data"]:
        item = dict(zip(columns, row, strict=False))
        if int(item["interval"]) == interval:
            return str(item["begin"])[:10]
    raise RuntimeError(f"нет границы interval={interval} для {ticker}")


def month_windows(start: str, till: str) -> list[tuple[str, str]]:
    cursor = pd.Timestamp(start).replace(day=1)
    end = pd.Timestamp(till)
    windows = []
    while cursor <= end:
        month_end = cursor + pd.offsets.MonthEnd(0)
        left = max(cursor, pd.Timestamp(start))
        right = min(month_end, end)
        windows.append((left.strftime("%Y-%m-%d"), right.strftime("%Y-%m-%d")))
        cursor = month_end + pd.Timedelta(days=1)
    return windows


def clean_page(rows: list, columns: list) -> pd.DataFrame:
    frame = load_markets.clean_candles(pd.DataFrame(rows, columns=columns))
    cutoff = pd.Timestamp(load_markets.TILL) + pd.Timedelta(days=1)
    return frame[frame["ts"] < cutoff].drop_duplicates("ts", keep="last").reset_index(drop=True)


def download_window(conn: sqlite3.Connection, ticker: str, url: str, timeframe: str, interval: int, left: str, right: str) -> int:
    start = 0
    written = 0
    while True:
        payload = load_markets.iss_get(url, {
            "interval": interval,
            "from": left,
            "till": right,
            "start": start,
            "iss.meta": "off",
        })
        candles = payload["candles"]
        rows = candles["data"]
        if not rows:
            break
        frame = clean_page(rows, candles["columns"])
        written += load_markets.write_frame(
            conn,
            frame,
            timeframe,
            f"ISS candles interval {interval}",
        )
        start += len(rows)
        if len(rows) < load_markets.PAGE:
            break
        time.sleep(0.12)
    conn.commit()
    return written


def iss_last(url: str, interval: int, day: str) -> str | None:
    start = 0
    last = None
    while True:
        payload = load_markets.iss_get(url, {
            "interval": interval,
            "from": day,
            "till": day,
            "start": start,
            "iss.meta": "off",
        })
        rows = payload["candles"]["data"]
        if not rows:
            break
        last = str(rows[-1][6])
        start += len(rows)
        if len(rows) < load_markets.PAGE:
            break
    return last


def load_ticker(ticker: str) -> dict:
    path = OUT / f"{ticker}.sqlite"
    if not path.exists():
        raise RuntimeError(f"нет базы {path.name}")
    board = load_markets.primary_board(ticker)
    url = load_markets.candle_url(board, ticker)
    result = {"ticker": ticker, "status": "ok", "series": {}}
    with sqlite3.connect(path, timeout=60) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        for timeframe, interval in INTERVALS:
            begin = border_begin(board, ticker, interval)
            expected = iss_last(url, interval, load_markets.TILL)
            bounds = conn.execute(
                "SELECT COUNT(*), MIN(ts), MAX(ts) FROM candles WHERE timeframe = ?",
                (timeframe,),
            ).fetchone()
            already = (
                bounds[0]
                and bounds[1]
                and str(bounds[1])[:10] == begin
                and expected
                and bounds[2] == expected
            )
            started = time.perf_counter()
            written = 0
            if already:
                print(f"{ticker} {timeframe} already complete {bounds[1]} .. {bounds[2]}", flush=True)
            else:
                conn.execute("DELETE FROM candles WHERE timeframe = ?", (timeframe,))
                conn.commit()
                windows = month_windows(begin, load_markets.TILL)
                for index, (left, right) in enumerate(windows, start=1):
                    written += download_window(conn, ticker, url, timeframe, interval, left, right)
                    if index == 1 or index == len(windows) or index % 6 == 0:
                        print(f"{ticker} {timeframe} {left}..{right} written {written}", flush=True)
                bounds = conn.execute(
                    "SELECT COUNT(*), MIN(ts), MAX(ts) FROM candles WHERE timeframe = ?",
                    (timeframe,),
                ).fetchone()
                if expected and bounds[2] != expected:
                    raise RuntimeError(f"{ticker} {timeframe}: последняя свеча {bounds[2]}, ISS {expected}")
            result["series"][timeframe] = {
                "requested_from": begin,
                "written": written,
                "bars": bounds[0],
                "from": bounds[1],
                "to": bounds[2],
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
        meta = {
            "minutes_retrieved": load_markets.RETRIEVED,
            "minutes_till": load_markets.TILL,
            "minutes_note": "1M и 10M — свечи ISS, загрузка помесячно. Архив сделок без платной подписки недоступен.",
        }
        for key, value in meta.items():
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
        conn.commit()
    return result


def main() -> None:
    symbols = SHORT_FIRST
    if "--symbols" in sys.argv:
        symbols = tuple(sys.argv[sys.argv.index("--symbols") + 1].split(","))
    report = []
    pending = list(symbols)
    for attempt in range(2):
        failed = []
        for ticker in pending:
            try:
                item = load_ticker(ticker)
            except Exception as exc:
                item = {"ticker": ticker, "status": "error", "error": str(exc)}
                failed.append(ticker)
            report = [row for row in report if row.get("ticker") != ticker]
            report.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if not failed or attempt == 1:
            break
        print("retry " + ",".join(failed), flush=True)
        pending = failed
        time.sleep(20)


if __name__ == "__main__":
    main()
