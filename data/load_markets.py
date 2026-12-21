"""Отдельная SQLite-база на тикер со скрина и полная история ISS.

1H и D берутся со свечей ISS. 2H и 4H собираются из подряд идущих
часовых баров одного дня с сохранением коротких завершённых частей сессии.
Ряды разных тикеров не склеиваются.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tls import TlsError, explain_tls, verified_session
from analysis.market_periods import aggregate_hours, moscow_now

OUT_DIR = ROOT / "data" / "markets"
RETRIEVED = "2026-12-19"
TILL = "2026-12-18"
PAGE = 500

# Тикеры видны в боковой колонке скрина. IMOEX2 — индекс всех сессий, IMOEXF — фьючерс.
TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)

NOTES = {
    "IMOEX2": "Индекс всех сессий, не склейка с IMOEX. Расчёт в выходные сессии биржа начала 28.06.2025.",
    "IMOEXF": "Вечный фьючерс на IMOEX, рынок FORTS. Это не индекс и не склейка с IMOEX2.",
    "T": "ISS отдаёт историю под кодом T. Ряд TCSG отдельно не подмешивается.",
    "YDEX": "История YNDX не склеивается.",
    "X5": "История FIVE не склеивается.",
    "OZPH": "Это не замена OZON. Оба тикера хранятся отдельно.",
}

DDL = """
CREATE TABLE IF NOT EXISTS candles (
    timeframe TEXT NOT NULL,
    ts TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    value REAL,
    source TEXT NOT NULL,
    PRIMARY KEY (timeframe, ts)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

SESSION = verified_session("Investor/market-history")


def iss_get(url: str, params: dict | None = None) -> dict:
    delay = 1.0
    last = None
    for attempt in range(4):
        try:
            response = SESSION.get(url, params=params or {}, timeout=40)
            if response.status_code in (429, 503) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, TlsError) as exc:
            last = exc
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(explain_tls(last) if last else f"ISS не ответил: {url}") from last


def primary_board(ticker: str) -> dict:
    payload = iss_get(
        f"https://iss.moex.com/iss/securities/{ticker}.json",
        {"iss.only": "boards", "iss.meta": "off"},
    )
    columns = payload.get("boards", {}).get("columns") or []
    rows = payload.get("boards", {}).get("data") or []
    records = [dict(zip(columns, row, strict=False)) for row in rows]
    primary = next((item for item in records if item.get("is_primary") == 1), None)
    if primary is None and records:
        primary = records[0]
    if primary is None:
        raise RuntimeError(f"нет площадки ISS для {ticker}")
    return primary


def candle_url(board: dict, ticker: str) -> str:
    engine = board["engine"]
    market = board["market"]
    return (
        f"https://iss.moex.com/iss/engines/{engine}/markets/{market}"
        f"/securities/{ticker}/candles.json"
    )


def clean_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Нормализует свечи ISS и исключает некорректные цены и объёмы."""
    frame["ts"] = pd.to_datetime(frame["begin"])
    if "value" not in frame.columns:
        frame["value"] = None
    frame = frame[["ts", "open", "high", "low", "close", "volume", "value"]].copy()
    for column in ("open", "high", "low", "close", "volume", "value"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["ts", "open", "high", "low", "close", "volume"])
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    frame = frame[frame["high"] >= frame["low"]]
    frame = frame[frame["open"].between(frame["low"], frame["high"])]
    frame = frame[frame["close"].between(frame["low"], frame["high"])]
    return frame[frame["volume"] >= 0]


def fetch_interval(url: str, interval: int, start_from: str, till: str | None = None) -> pd.DataFrame:
    last_day = till or TILL
    frames = []
    start = 0
    while True:
        payload = iss_get(url, {
            "interval": interval,
            "from": start_from,
            "till": last_day,
            "start": start,
            "iss.meta": "off",
        })
        candles = payload["candles"]
        rows = candles["data"]
        if not rows:
            break
        frames.append(pd.DataFrame(rows, columns=candles["columns"]))
        start += len(rows)
        if len(rows) < PAGE:
            break
        time.sleep(0.2)
    if not frames:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "value"])
    frame = clean_candles(pd.concat(frames, ignore_index=True))
    frame = frame.sort_values("ts").drop_duplicates("ts", keep="last")
    cutoff = pd.Timestamp(last_day) + pd.Timedelta(days=1)
    return frame[frame["ts"] < cutoff].reset_index(drop=True)


def group_hours(hourly: pd.DataFrame, size: int) -> pd.DataFrame:
    """Сохраняет короткие закрытые группы; не объединяет дни и разрывы."""
    return aggregate_hours(hourly, size, cutoff=moscow_now()).reset_index()


def write_frame(conn: sqlite3.Connection, frame: pd.DataFrame, timeframe: str, source: str) -> int:
    if frame.empty:
        return 0
    rows = [
        (
            timeframe,
            pd.Timestamp(row.ts).strftime("%Y-%m-%d %H:%M:%S"),
            float(row.open),
            float(row.high),
            float(row.low),
            float(row.close),
            float(row.volume),
            None if pd.isna(row.value) else float(row.value),
            source,
        )
        for row in frame.itertuples(index=False)
    ]
    conn.executemany(
        """
        INSERT INTO candles (timeframe, ts, open, high, low, close, volume, value, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(timeframe, ts) DO UPDATE SET
            open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
            volume=excluded.volume, value=excluded.value, source=excluded.source
        """,
        rows,
    )
    return len(rows)


def quality(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"bars": 0}
    stamps = pd.to_datetime(frame["ts"])
    weekend = int(stamps.dt.day_of_week.isin([5, 6]).sum())
    return {
        "bars": int(len(frame)),
        "start": stamps.min().strftime("%Y-%m-%d %H:%M:%S"),
        "end": stamps.max().strftime("%Y-%m-%d %H:%M:%S"),
        "volume_zero": int((frame["volume"] <= 0).sum()),
        "value_present": int(frame["value"].notna().sum()),
        "weekend_bars": weekend,
        "duplicate_ts": int(frame["ts"].duplicated().sum()),
    }


def load_ticker(ticker: str) -> dict:
    ticker = str(ticker or "").strip().upper()
    if ticker not in TICKERS:
        raise ValueError("Этого инструмента нет в рабочем списке.")
    path = OUT_DIR / f"{ticker}.sqlite"
    if path.exists():
        raise FileExistsError(f"База {ticker} уже существует; используйте обновление, а не повторное создание.")
    board = primary_board(ticker)
    url = candle_url(board, ticker)
    listed_from = str(board.get("history_from") or "1997-01-01")[:10]
    # Границы ISS для фьючерса IMOEXF обрезают дневные свечи. Запрос идёт с запасом, ряд начинается с первого ответа ISS.
    hourly_from = "1990-01-01"
    daily_from = "1990-01-01"
    hourly = fetch_interval(url, 60, hourly_from)
    daily = fetch_interval(url, 24, daily_from)
    two = group_hours(hourly, 2)
    four = group_hours(hourly, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Атомарная защита и от другой программы, создавшей базу во время запроса ISS.
    with path.open("xb"):
        pass
    with sqlite3.connect(path) as conn:
        conn.executescript(DDL)
        counts = {
            "1H": write_frame(conn, hourly, "1H", "ISS candles interval 60"),
            "2H": write_frame(conn, two, "2H", "local v2 aggregation of consecutive 1H; short parts retained"),
            "4H": write_frame(conn, four, "4H", "local v2 aggregation of consecutive 1H; short parts retained"),
            "D": write_frame(conn, daily, "D", "ISS candles interval 24"),
        }
        volume_zero = int((hourly["volume"] <= 0).sum()) if len(hourly) else 0
        volume_note = "объём ISS присутствует" if volume_zero < len(hourly) else "сопоставимый объём в свечах ISS равен 0, оборот сохранён в value"
        meta = {
            "ticker": ticker,
            "engine": board.get("engine"),
            "market": board.get("market"),
            "board": board.get("boardid"),
            "history_from": None if hourly.empty and daily.empty else min(
                stamp for stamp in (
                    None if hourly.empty else str(hourly["ts"].min()),
                    None if daily.empty else str(daily["ts"].min()),
                ) if stamp
            ),
            "hourly_from": None if hourly.empty else str(hourly["ts"].min()),
            "daily_from": None if daily.empty else str(daily["ts"].min()),
            "request_from": hourly_from,
            "listed_from": listed_from,
            "history_till_requested": TILL,
            "retrieved": RETRIEVED,
            "volume_note": volume_note,
            "weekend_note": "Бары субботы и воскресенья сохранены. Выходная сессия не склеивается с соседним днём.",
            "instrument_note": NOTES.get(ticker, ""),
            "splice": "ряды других тикеров не добавлялись",
            "tls": "локальная цепочка сертификата iss.moex.com не прошла проверку, загрузка шла по публичному ISS",
            "counts": counts,
            "quality": {"1H": quality(hourly), "D": quality(daily), "2H": quality(two), "4H": quality(four)},
        }
        for key, value in meta.items():
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value),
            )
        conn.commit()
    return {"ticker": ticker, "path": str(path), "counts": counts, "quality": meta["quality"], "volume_note": volume_note}


def _read_timeframe(conn: sqlite3.Connection, timeframe: str) -> pd.DataFrame:
    frame = pd.read_sql_query(
        "SELECT ts, open, high, low, close, volume, value FROM candles WHERE timeframe=? ORDER BY ts",
        conn,
        params=(timeframe,),
    )
    if frame.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "value"])
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame


def refresh_ticker(ticker: str, *, till: str | None = None) -> dict:
    """Дописывает локальную базу тикера. Файл не удаляет и чужие ряды не подмешивает."""
    code = str(ticker or "").strip().upper()
    if code not in TICKERS:
        raise ValueError("Этого инструмента нет в рабочем списке.")
    path = OUT_DIR / f"{code}.sqlite"
    if not path.exists():
        raise FileNotFoundError(code)
    last_day = till or pd.Timestamp.now().strftime("%Y-%m-%d")
    board = primary_board(code)
    url = candle_url(board, code)
    with sqlite3.connect(path) as conn:
        hourly_before = _read_timeframe(conn, "1H")
        daily_before = _read_timeframe(conn, "D")
        hourly_from = "1990-01-01" if hourly_before.empty else str(pd.Timestamp(hourly_before["ts"].iloc[-1]).date())
        daily_from = "1990-01-01" if daily_before.empty else str(pd.Timestamp(daily_before["ts"].iloc[-1]).date())
        hourly_new = fetch_interval(url, 60, hourly_from, till=last_day)
        daily_new = fetch_interval(url, 24, daily_from, till=last_day)
        write_frame(conn, hourly_new, "1H", "ISS candles interval 60")
        write_frame(conn, daily_new, "D", "ISS candles interval 24")
        hourly = _read_timeframe(conn, "1H")
        daily = _read_timeframe(conn, "D")
        added_daily = int(len(daily) - len(daily_before))
        added_hourly = int(len(hourly) - len(hourly_before))
        meta = {
            "retrieved": last_day,
            "history_till_requested": last_day,
            "refresh_note": ("Исходные 1H и D обновлены без склейки тикеров. Сохранённые ранее 2H/4H "
                             "не менялись; рабочий график строит их из 1H при открытии."),
        }
        for key, value in meta.items():
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
        conn.commit()
    journal = {
        "ticker": code,
        "till": last_day,
        "added_daily": added_daily,
        "added_hourly": added_hourly,
        "daily_end": None if daily.empty else str(pd.Timestamp(daily["ts"].iloc[-1])),
        "hourly_end": None if hourly.empty else str(pd.Timestamp(hourly["ts"].iloc[-1])),
        "daily_bars": int(len(daily)),
        "hourly_bars": int(len(hourly)),
    }
    log_path = OUT_DIR / "refresh_log.jsonl"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(journal, ensure_ascii=False) + "\n")
    return journal


def main() -> None:
    report = []
    for ticker in TICKERS:
        started = time.perf_counter()
        try:
            item = load_ticker(ticker)
            item["elapsed_sec"] = round(time.perf_counter() - started, 1)
            item["status"] = "ok"
        except Exception as exc:
            item = {"ticker": ticker, "status": "error", "error": str(exc)}
        report.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    target = OUT_DIR / ("manifest-load-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8] + ".json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
