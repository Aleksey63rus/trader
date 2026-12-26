"""Причинная сборка периодов из локальных исходных свечей.

Ряды ISS не изменяются. Части сессии не склеиваются через разрыв или полночь;
короткая свеча сохраняет фактический конец и число часовых исходных свечей.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEK_POLICY = "calendar-monday-sunday-closed-v2"
HOUR_POLICY = "consecutive-hours-with-short-segments-v2"
DATA_TIMEZONE = "Europe/Moscow"


def moscow_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=DATA_TIMEZONE).tz_localize(None)


def moscow_clock(now=None) -> pd.Timestamp:
    """Все границы периодов считаются в московском времени без пояса в индексе."""
    if now is None:
        return moscow_now()
    stamp = pd.Timestamp(now)
    if stamp.tzinfo is not None:
        return stamp.tz_convert(DATA_TIMEZONE).tz_localize(None)
    return stamp


def period_close_at(stamp, timeframe: str, *, confirmed_at=None) -> pd.Timestamp:
    """Момент, после которого свеча выбранного интервала считается закрытой."""
    start = moscow_clock(stamp)
    code = str(timeframe or "D").upper()
    if confirmed_at is not None and not pd.isna(confirmed_at):
        return moscow_clock(confirmed_at)
    if code == "D":
        return start.normalize() + pd.Timedelta(days=1)
    if code == "W":
        sunday = start.normalize() + pd.Timedelta(days=(6 - int(start.day_of_week)) % 7)
        return sunday + pd.Timedelta(days=1)
    if code == "M":
        month_end = (start + pd.offsets.MonthEnd(0)).normalize()
        return month_end + pd.Timedelta(days=1)
    hours = {"1H": 1, "2H": 2, "4H": 4, "8H": 8}.get(code)
    if hours is None:
        raise ValueError("Такой интервал закрытия не поддерживается.")
    return start + pd.Timedelta(hours=hours)


def last_bar_is_open(history: pd.DataFrame, timeframe: str, now=None) -> bool:
    """Последняя свеча ещё не закрыта, если её период не закончился по Москве."""
    if history is None or history.empty:
        return False
    clock = moscow_clock(now)
    confirmed = history["confirmed_at"].iloc[-1] if "confirmed_at" in history.columns else None
    return period_close_at(history.index[-1], timeframe, confirmed_at=confirmed) > clock


def intraday_cutoff(as_of: str | None, *, now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Дата означает окончание дня, время — точный момент; будущее не доступно."""
    clock = moscow_clock(now)
    if not as_of:
        return clock
    stamp = pd.Timestamp(as_of)
    if pd.isna(stamp) or stamp.tzinfo is not None:
        raise ValueError("Укажите московскую дату или местное время без часового пояса.")
    date_only = stamp == stamp.normalize() and "T" not in as_of and " " not in as_of.strip()
    requested = stamp.normalize() + pd.Timedelta(days=1) if date_only else stamp
    return min(requested, clock)


def closed_daily(daily: pd.DataFrame, *, as_of: str | None = None, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Дневная свеча доступна для анализа только после окончания её дня."""
    if daily.empty:
        return daily.copy()
    frame = daily.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    cutoff = intraday_cutoff(as_of, now=now)
    return frame.loc[frame.index.normalize() + pd.Timedelta(days=1) <= cutoff].copy()


def aggregate_hours(hourly: pd.DataFrame, size: int, *, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Закрытые группы подряд идущих 1H; короткие части завершённых сессий сохранены.

    Неполная последняя группа становится известна не раньше конца календарного
    дня либо закрытия следующей часовой свечи после разрыва. Формирующаяся
    последняя группа в результат анализа не попадает.
    """
    if size not in (2, 4, 8):
        raise ValueError("Поддерживаются группы по 2, 4 или 8 часов.")
    empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "value", "source_hours", "period_end", "confirmed_at", "shortened", "bad_source_bars"])
    empty.index = pd.DatetimeIndex([], name="ts")
    if hourly.empty:
        return empty
    frame = hourly.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "ts" not in frame.columns:
            raise ValueError("У часового ряда отсутствует время свечи.")
        frame = frame.set_index(pd.to_datetime(frame.pop("ts")))
    frame.index.name = "ts"
    frame = frame.sort_index()
    cutoff = pd.Timestamp(cutoff)
    if frame.index.tz is not None:
        raise ValueError("Часовой ряд содержит неоднозначное время.")
    frame = frame.loc[frame.index + pd.Timedelta(hours=1) <= cutoff].copy()
    if frame.empty:
        return empty
    if frame.index.has_duplicates:
        raise ValueError("Часовой ряд содержит повторное время.")
    if (frame.index.to_series().diff().dropna() < pd.Timedelta(hours=1)).any():
        raise ValueError("Часовые свечи перекрываются по времени.")
    if "value" not in frame:
        frame["value"] = np.nan
    stamps = frame.index.to_series(index=frame.index)
    breaks = stamps.diff().ne(pd.Timedelta(hours=1)) | stamps.dt.normalize().ne(stamps.shift().dt.normalize())
    run = breaks.cumsum()
    position = frame.groupby(run, sort=False).cumcount()
    bucket = (run.astype(str) + ":" + (position // size).astype(str)).to_numpy()
    frame["_stamp"] = frame.index
    groups = frame.groupby(bucket, sort=False)
    out = groups.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                     close=("close", "last"), volume=("volume", "sum"), value=("value", "sum"),
                     source_hours=("_stamp", "size"), ts=("_stamp", "first"),
                     _last=("_stamp", "last"), _value_count=("value", "count"))
    if "source" in frame:
        out["source"] = groups["source"].first().fillna("источник не указан")
        for key in groups["source"].nunique().loc[lambda counts: counts > 1].index:
            out.at[key, "source"] = "; ".join(sorted(str(item) for item in groups.get_group(key)["source"].dropna().unique()))
    out.loc[out["_value_count"] != out["source_hours"], "value"] = np.nan
    out["period_end"] = out["_last"] + pd.Timedelta(hours=1)
    out["shortened"] = out["source_hours"] < size
    invalid = (
        (frame["high"] < frame["low"])
        | (frame["open"] > frame["high"])
        | (frame["open"] < frame["low"])
        | (frame["close"] > frame["high"])
        | (frame["close"] < frame["low"])
        | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (frame["volume"] < 0)
        | frame[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
    )
    day_end = out["_last"].dt.normalize() + pd.Timedelta(days=1)
    next_closed = out["ts"].shift(-1) + pd.Timedelta(hours=1)
    detected = pd.concat([day_end, next_closed], axis=1).min(axis=1)
    out["confirmed_at"] = out["period_end"].where(~out["shortened"], detected)
    out["bad_source_bars"] = invalid.groupby(bucket, sort=False).sum().astype(int)
    out = out.loc[out["confirmed_at"] <= cutoff].drop(columns=["_last", "_value_count"])
    return out.set_index("ts")


def calendar_weeks(daily: pd.DataFrame, *, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Завершённые календарные недели: понедельник–воскресенье.

    Никаких свечей за дни без данных не создаётся. Если момент просмотра не
    задан, состояние известно только к концу последней исходной дневной свечи.
    """
    frame = daily.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    if frame.empty:
        return frame
    frame = frame.sort_index()
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else frame.index[-1].normalize() + pd.Timedelta(days=1)
    frame = closed_daily(frame, now=cutoff)
    if frame.empty:
        return frame
    if frame.index.normalize().has_duplicates:
        raise ValueError("В дневном ряду повторяются даты.")
    columns = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    weekly = frame.resample("W-SUN").agg(columns).dropna()
    invalid = ((frame["high"] < frame["low"]) | (frame["open"] > frame["high"])
               | (frame["open"] < frame["low"]) | (frame["close"] > frame["high"])
               | (frame["close"] < frame["low"]) | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
               | (frame["volume"] < 0) | frame[["open", "high", "low", "close", "volume"]].isna().any(axis=1))
    weekly["bad_source_bars"] = invalid.resample("W-SUN").sum().reindex(weekly.index, fill_value=0).astype(int)
    return weekly.loc[weekly.index.normalize() + pd.Timedelta(days=1) <= cutoff]
