"""Сохранённые производные свечи в отдельных SQLite-файлах.

Исходную базу тикера открываем только для чтения: её файл и отпечатки старых
исследований не изменяются. При изменении исходной базы производный ряд
перестраивается; устаревшие свечи не возвращаются как актуальные.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from analysis.history import normalize_symbol
from analysis.market_periods import HOUR_POLICY, WEEK_POLICY, aggregate_hours, calendar_weeks

DERIVED_DIR = Path(__file__).resolve().parents[1] / "data" / "derived_periods"
POLICY = f"stored-periods-v3|{HOUR_POLICY}|{WEEK_POLICY}|calendar-month-v1|8h|quality-source-v1|pandas-{pd.__version__}"
DERIVED = ("2H", "4H", "8H", "W", "M")
PREFIX_SCHEMA = "closed-prefix-v1"


class SourceChanged(RuntimeError):
    """Источник изменился во время чтения или сохранения производного ряда."""


DDL = """
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS periods (
    timeframe TEXT NOT NULL, ts TEXT NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
    volume REAL NOT NULL, value REAL, source_hours INTEGER, source TEXT,
    period_end TEXT, shortened INTEGER, confirmed_at TEXT, bad_source_bars INTEGER,
    PRIMARY KEY(timeframe, ts)
);
"""


def enabled() -> bool:
    flag = os.getenv("INVESTOR_DERIVED_PERIODS")
    return flag != "0" and ("pytest" not in sys.modules or flag == "1")


def cache_path(symbol: str, *, directory: Path | None = None) -> Path:
    return (directory or DERIVED_DIR) / f"{normalize_symbol(symbol)}.sqlite"


def source_token(path: Path) -> str:
    """Отмечает замену базы и изменение как основной базы, так и её WAL."""
    parts = []
    for item in (path, Path(str(path) + "-wal")):
        try:
            stat = item.stat()
            parts.append([stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino])
        except FileNotFoundError:
            if item == path:
                raise
            parts.append(None)
    return json.dumps([str(path.resolve()), parts], separators=(",", ":"))


def _source_frames(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=10)
    try:
        # Один снимок для двух рядов, даже если другая программа пишет в базу.
        conn.execute("BEGIN")
        frames = []
        for code in ("1H", "D"):
            frame = pd.read_sql_query(
                "SELECT ts, open, high, low, close, volume, value, source FROM candles WHERE timeframe=? ORDER BY ts",
                conn, params=(code,),
            )
            frame["ts"] = pd.to_datetime(frame["ts"])
            frames.append(frame.set_index("ts"))
        return frames[0], frames[1]
    finally:
        conn.close()


def _metadata(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=3)
    try:
        return dict(conn.execute("SELECT key, value FROM metadata"))
    except sqlite3.Error:
        return {}
    finally:
        conn.close()


def _source_content_id(hourly: pd.DataFrame, daily: pd.DataFrame) -> str:
    """Отпечаток именно часовых и дневных полей, включая источник и оборот."""
    digest = hashlib.sha256(b"investor-period-source-v1\n")
    for frame in (hourly, daily):
        digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _prefix_id(frame: pd.DataFrame, before: pd.Timestamp) -> str:
    """Проверяет все строки до дня, который допускается пересобрать."""
    prefix = frame.loc[frame.index < before]
    return _source_content_id(prefix, prefix.iloc[0:0])


def _new_metadata(hourly: pd.DataFrame, daily: pd.DataFrame, token: str, content_id: str) -> dict[str, str]:
    hour_day = pd.Timestamp(hourly.index[-1]).normalize()
    daily_day = pd.Timestamp(daily.index[-1]).normalize()
    return {
        "source_token": token, "source_content_id": content_id, "policy": POLICY,
        "last_hour": _timestamp(hourly.index[-1]), "last_daily": _timestamp(daily.index[-1]),
        "prefix_schema": PREFIX_SCHEMA,
        "hour_prefix_id": _prefix_id(hourly, hour_day),
        "daily_prefix_id": _prefix_id(daily, daily_day),
    }


def _timestamp(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S.%f")


def _records(code: str, frame: pd.DataFrame):
    for stamp, row in frame.iterrows():
        def num(key):
            value = row.get(key)
            return None if value is None or pd.isna(value) else float(value)

        count = row.get("source_hours")
        shortened = row.get("shortened")
        bad = row.get("bad_source_bars")
        source = row.get("source")
        yield (
            code, _timestamp(stamp), float(row["open"]), float(row["high"]), float(row["low"]),
            float(row["close"]), float(row["volume"]), num("value"),
            None if count is None or pd.isna(count) else int(count),
            None if source is None or pd.isna(source) else str(source),
            _timestamp(row.get("period_end")),
            None if shortened is None or pd.isna(shortened) else int(bool(shortened)),
            _timestamp(row.get("confirmed_at")),
            None if bad is None or pd.isna(bad) else int(bad),
        )


def _rebuild_once(symbol: str, source_path: Path, *, directory: Path | None = None, force: bool = False) -> dict:
    """Атомарно обновляет отдельную базу и проверяет неизменность источника."""
    from analysis.chart_history import monthly_from_daily

    path = cache_path(symbol, directory=directory)
    before = source_token(source_path)
    meta = _metadata(path)
    if (not force and meta.get("source_token") == before and meta.get("policy") == POLICY
            and meta.get("prefix_schema") == PREFIX_SCHEMA):
        return {"symbol": normalize_symbol(symbol), "status": "current"}
    hourly, daily = _source_frames(source_path)
    if hourly.empty or daily.empty:
        raise ValueError("Для сохранения периодов нужны исходные часовые и дневные свечи.")
    content_id = _source_content_id(hourly, daily)
    if source_token(source_path) != before:
        raise SourceChanged("Исходная база менялась во время проверки периодов.")
    metadata = _new_metadata(hourly, daily, before, content_id)
    if not force and meta.get("policy") == POLICY and meta.get("source_content_id") == content_id:
        with sqlite3.connect(path, timeout=20) as conn:
            conn.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)", metadata.items())
            conn.commit()
        return {"symbol": normalize_symbol(symbol), "status": "source_unchanged"}
    tail_only = False
    if not force and meta.get("policy") == POLICY and meta.get("prefix_schema") == PREFIX_SCHEMA:
        hour_start = pd.Timestamp(meta["last_hour"]).normalize()
        daily_start = pd.Timestamp(meta["last_daily"]).normalize()
        tail_only = (_prefix_id(hourly, hour_start) == meta.get("hour_prefix_id")
                     and _prefix_id(daily, daily_start) == meta.get("daily_prefix_id"))
    if hourly.index.has_duplicates or (hourly.index.to_series().diff().dropna() < pd.Timedelta(hours=1)).any():
        raise ValueError("Часовые свечи повторяются или перекрываются по времени.")
    end_hourly = max(hourly.index[-1].normalize() + pd.Timedelta(days=1),
                     hourly.index[-1] + pd.Timedelta(hours=1))
    end_daily = daily.index[-1].normalize() + pd.Timedelta(days=45)
    if tail_only:
        hour_tail = hourly.loc[hourly.index >= hour_start]
        week_start = daily_start - pd.Timedelta(days=daily_start.day_of_week)
        month_start = daily_start.replace(day=1)
        weekly_tail = daily.loc[daily.index >= week_start]
        monthly_tail = daily.loc[daily.index >= month_start]
    else:
        hour_tail, weekly_tail, monthly_tail = hourly, daily, daily
    periods = {f"{size}H": aggregate_hours(hour_tail, size, cutoff=end_hourly) for size in (2, 4, 8)}
    periods["W"] = calendar_weeks(weekly_tail, cutoff=end_daily)
    periods["M"] = monthly_from_daily(monthly_tail, cutoff=end_daily)
    if source_token(source_path) != before:
        raise SourceChanged("Исходная база менялась во время сборки периодов; повторите обновление.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=20) as conn:
        conn.executescript(DDL)
        conn.execute("BEGIN IMMEDIATE")
        if tail_only:
            conn.execute("DELETE FROM periods WHERE timeframe IN ('2H','4H','8H') AND ts>=?", (_timestamp(hour_start),))
            conn.execute("DELETE FROM periods WHERE timeframe='W' AND ts>=?", (_timestamp(week_start + pd.Timedelta(days=6)),))
            conn.execute("DELETE FROM periods WHERE timeframe='M' AND ts>=?", (_timestamp(month_start + pd.offsets.MonthEnd()),))
        else:
            conn.execute("DELETE FROM periods")
        for code, frame in periods.items():
            conn.executemany("INSERT INTO periods VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", _records(code, frame))
        if source_token(source_path) != before:
            raise SourceChanged("Исходная база изменилась при сохранении периодов.")
        conn.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)", metadata.items())
        conn.commit()
    return {"symbol": normalize_symbol(symbol), "status": "tail_updated" if tail_only else "rebuilt",
            "counts": {code: len(frame) for code, frame in periods.items()}}


def rebuild(symbol: str, source_path: Path, *, directory: Path | None = None, force: bool = False) -> dict:
    """Повторяет один раз, если источник или WAL изменились при чтении."""
    from analysis.contour import is_frozen

    if is_frozen(symbol):
        return {"symbol": normalize_symbol(symbol), "status": "frozen"}
    for attempt in range(2):
        try:
            return _rebuild_once(symbol, source_path, directory=directory, force=force)
        except SourceChanged:
            if attempt == 1:
                raise
    raise AssertionError("Недостижимое состояние повторной проверки.")


def try_load(symbol: str, source_path: Path, code: str, cutoff: pd.Timestamp, *, directory: Path | None = None, build: bool = True):
    """Возвращает готовый ряд и дату последнего исходного часа либо None."""
    if code not in DERIVED:
        return None
    target = cache_path(symbol, directory=directory)
    try:
        before = source_token(source_path)
        meta = _metadata(target)
        if meta.get("source_token") != before or meta.get("policy") != POLICY:
            from analysis.contour import is_frozen

            if not build or is_frozen(symbol):
                return None
            rebuild(symbol, source_path, directory=directory)
            before = source_token(source_path)
            meta = _metadata(target)
            if meta.get("source_token") != before or meta.get("policy") != POLICY:
                return None
        conn = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True, timeout=3)
        try:
            if code in {"2H", "4H", "8H"}:
                cols = "ts, open, high, low, close, volume, value, source_hours, source, period_end, shortened, confirmed_at, bad_source_bars"
                query = f"SELECT {cols} FROM periods WHERE timeframe=? AND confirmed_at<=? AND period_end<=? ORDER BY ts"
                limit = _timestamp(cutoff)
                params = (code, limit, limit)
            else:
                cols = "ts, open, high, low, close, volume, bad_source_bars"
                query = f"SELECT {cols} FROM periods WHERE timeframe=? AND ts<=? ORDER BY ts"
                limit = _timestamp(pd.Timestamp(cutoff).normalize() - pd.Timedelta(days=1))
                params = (code, limit)
            frame = pd.read_sql_query(query, conn, params=params)
        finally:
            conn.close()
        if source_token(source_path) != before:
            return None
        if frame.empty:
            # Для пустого среза форма результата зависит от того, были ли вообще
            # закрытые исходные часы. Исходная функция сохранит этот контракт.
            return None
        frame["ts"] = pd.to_datetime(frame["ts"])
        frame = frame.set_index("ts")
        frame.index = frame.index.as_unit("us")
        if code in {"2H", "4H", "8H"} and not frame.empty:
            frame["period_end"] = pd.to_datetime(frame["period_end"])
            frame["confirmed_at"] = pd.to_datetime(frame["confirmed_at"])
            frame["shortened"] = frame["shortened"].astype(bool)
            frame["source_hours"] = frame["source_hours"].astype(int)
            frame["value"] = pd.to_numeric(frame["value"], errors="coerce").astype(float)
        if "bad_source_bars" in frame and not frame.empty:
            frame["bad_source_bars"] = frame["bad_source_bars"].fillna(0).astype(int)
        if code == "M" and len(frame) > 1:
            try:
                frame.index.freq = pd.infer_freq(frame.index)
            except ValueError:
                pass
        return frame, pd.Timestamp(meta["last_hour"])
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError):
        # Неподтверждённый кэш не используется: вызывающий код соберёт ряд из источника.
        return None


def try_calendar_for_daily(symbol: str, source_path: Path, code: str, daily: pd.DataFrame,
                           cutoff: pd.Timestamp, *, directory: Path | None = None, build: bool = True):
    """Берёт W/M только если исходный дневной префикс совпадает с переданным."""
    if code not in {"W", "M"} or daily.empty:
        return None
    fields = ["open", "high", "low", "close", "volume"]
    if not isinstance(daily.index, pd.DatetimeIndex) or any(field not in daily for field in fields):
        return None
    try:
        before = source_token(source_path)
        conn = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True, timeout=3)
        try:
            source = pd.read_sql_query(
                "SELECT ts, open, high, low, close, volume FROM candles WHERE timeframe='D' AND ts<=? ORDER BY ts",
                conn, params=(_timestamp(daily.index[-1]),),
            )
        finally:
            conn.close()
        source["ts"] = pd.to_datetime(source["ts"])
        source = source.set_index("ts")
        if source_token(source_path) != before or not source[fields].equals(daily[fields]):
            return None
        stored = try_load(symbol, source_path, code, cutoff, directory=directory, build=build)
        return stored if source_token(source_path) == before else None
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError):
        return None
