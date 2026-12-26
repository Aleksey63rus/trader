"""Ряды для рабочего графика. Расчёт читает весь доступный ряд выбранного интервала."""
from __future__ import annotations

import sqlite3
import math

import pandas as pd

from analysis.history import market_db_path
from analysis.market_periods import aggregate_hours, calendar_weeks, closed_daily, intraday_cutoff
from market_sessions.calendar import load_evidence, session_for
from market_sessions.history import market_for

STORED = {"1H", "D"}
TIMEFRAMES = {
    "1H": "1 час",
    "2H": "2 часа",
    "4H": "4 часа",
    "8H": "8 часов",
    "D": "День",
    "W": "Неделя",
    "M": "Месяц",
}
PERIODS = {
    "all": None,
    "5y": pd.DateOffset(years=5),
    "1y": pd.DateOffset(years=1),
    "6m": pd.DateOffset(months=6),
    "3m": pd.DateOffset(months=3),
    "1m": pd.DateOffset(months=1),
    "5d": pd.DateOffset(days=5),
    "1d": pd.DateOffset(days=1),
}
PERIOD_LABELS = {
    "all": "Вся история",
    "5y": "5 лет",
    "1y": "1 год",
    "6m": "6 мес.",
    "3m": "3 мес.",
    "1m": "1 мес.",
    "5d": "5 дн.",
    "1d": "1 дн.",
}
DISPLAY_PAGE_BARS = 500
DEGREE_BY_TIMEFRAME = {
    "M": "primary",
    "W": "primary",
    "D": "intermediate",
    "4H": "minor",
    "8H": "minor",
    "2H": "minute",
    "1H": "minute",
}


def degree_for_timeframe(timeframe: str) -> str:
    return DEGREE_BY_TIMEFRAME.get(str(timeframe or "D").upper(), "intermediate")


def normalize_timeframe(value: str | None) -> str:
    code = (value or "D").upper()
    aliases = {"H1": "1H", "H2": "2H", "H4": "4H", "H8": "8H", "1D": "D", "1W": "W", "1M": "M", "MN": "M"}
    code = aliases.get(code, code)
    if code in {"1M", "5M", "10M", "15M", "30M", "M1", "M5", "M10", "M15", "M30"}:
        raise ValueError("Минутные графики не показываются.")
    if code not in TIMEFRAMES:
        raise ValueError("Такой интервал графика не поддерживается.")
    return code


def normalize_period(value: str | None) -> str:
    code = (value or "1y").lower()
    if code not in PERIODS:
        raise ValueError("Такой период показа не поддерживается.")
    return code


def _read_stored(symbol: str, timeframe: str) -> pd.DataFrame:
    path = market_db_path(symbol)
    if not path.exists():
        raise FileNotFoundError(symbol.upper())
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query(
            "SELECT ts, open, high, low, close, volume, value, source FROM candles WHERE timeframe=? ORDER BY ts",
            conn,
            params=(timeframe,),
        )
    finally:
        conn.close()
    if frame.empty:
        raise FileNotFoundError(symbol.upper())
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame.set_index("ts")


def monthly_from_daily(daily: pd.DataFrame, *, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Месячные свечи из дневных. Незакрытый последний месяц отбрасывается."""
    frame = daily.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    if frame.empty:
        return frame
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else frame.index[-1].normalize() + pd.Timedelta(days=1)
    frame = closed_daily(frame, now=cutoff)
    if frame.empty:
        return frame
    monthly = frame.resample("ME").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    invalid = ((frame["high"] < frame["low"]) | (frame["open"] > frame["high"])
               | (frame["open"] < frame["low"]) | (frame["close"] > frame["high"])
               | (frame["close"] < frame["low"]) | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
               | (frame["volume"] < 0) | frame[["open", "high", "low", "close", "volume"]].isna().any(axis=1))
    monthly["bad_source_bars"] = invalid.resample("ME").sum().reindex(monthly.index, fill_value=0).astype(int)
    return monthly.loc[monthly.index.normalize() + pd.Timedelta(days=1) <= cutoff]


def display_turnover(history: pd.DataFrame, timeframe: str, daily: pd.DataFrame | None = None) -> pd.Series:
    """Денежный оборот для отображения, с пропусками при неполных данных."""
    code = normalize_timeframe(timeframe)
    if code not in {"W", "M"}:
        values = history["value"] if "value" in history else pd.Series(index=history.index, dtype=float)
        values = pd.to_numeric(values, errors="coerce")
        return values.where(values.ge(0) & values.map(math.isfinite)).reindex(history.index)
    if daily is None or daily.empty or "value" not in daily or history.empty:
        return pd.Series(index=history.index, dtype=float)
    source = daily.loc[daily.index <= history.index[-1]].copy()
    values = pd.to_numeric(source["value"], errors="coerce")
    values = values.where(values.ge(0) & values.map(math.isfinite))
    freq = "W-SUN" if code == "W" else "ME"
    grouped = values.resample(freq)
    result = grouped.sum(min_count=1).where(grouped.count() == grouped.size())
    return result.reindex(history.index)


def incomplete_month_for_display(daily: pd.DataFrame, history: pd.DataFrame, *, now: pd.Timestamp) -> dict | None:
    """Текущий месяц из сохранённых дневных свечей, только для графика."""
    if daily is None or daily.empty or history is None or history.empty:
        return None
    now = pd.Timestamp(now)
    month = now.to_period("M")
    source = daily.loc[(daily.index.to_period("M") == month) & (daily.index <= now.normalize())].sort_index()
    month_end = month.end_time.normalize()
    if source.empty or month_end <= pd.Timestamp(history.index[-1]):
        return None
    columns = ["open", "high", "low", "close", "volume"]
    if any(column not in source for column in columns) or source.index.has_duplicates:
        return None
    numbers = source[columns].apply(pd.to_numeric, errors="coerce")
    if (numbers.isna().any().any() or not numbers.map(math.isfinite).all().all()
            or (numbers[["open", "high", "low", "close"]] <= 0).any().any()
            or (numbers["volume"] < 0).any() or (numbers["low"] > numbers["high"]).any()
            or (numbers["open"] < numbers["low"]).any() or (numbers["open"] > numbers["high"]).any()
            or (numbers["close"] < numbers["low"]).any() or (numbers["close"] > numbers["high"]).any()):
        return None
    values = pd.to_numeric(source["value"], errors="coerce") if "value" in source else pd.Series(dtype=float)
    turnover = float(values.sum()) if (len(values) == len(source) and values.notna().all()
                                       and values.ge(0).all() and values.map(math.isfinite).all()) else None
    return {"timestamp": month_end, "open": float(numbers["open"].iloc[0]),
            "high": float(numbers["high"].max()), "low": float(numbers["low"].min()),
            "close": float(numbers["close"].iloc[-1]), "volume": float(numbers["volume"].sum()),
            "value": turnover, "last_day": str(source.index[-1].date())}


def _confirmed_closed_tail(symbol: str, last_day: pd.Timestamp, cutoff: pd.Timestamp) -> pd.Timestamp:
    """Продвигает границу только через дни с подтверждённо закрытым рынком."""
    checked = pd.Timestamp(last_day).normalize() + pd.Timedelta(days=1)
    end = pd.Timestamp(cutoff).normalize()
    if checked >= end:
        return checked
    try:
        evidence = load_evidence()
        market = market_for(symbol.upper())
        while checked < end:
            if session_for(evidence, market, checked.date())["status"] != "closed":
                break
            checked += pd.Timedelta(days=1)
    except (OSError, ValueError, KeyError, TypeError):
        # Неизвестное или противоречивое расписание не закрывает пропуск.
        pass
    return checked


def load_chart_frame(symbol: str, timeframe: str, *, as_of: str | None = None) -> pd.DataFrame:
    code = normalize_timeframe(timeframe)
    if code in {"1H", "2H", "4H", "8H"}:
        cutoff = intraday_cutoff(as_of)
        if code != "1H":
            from analysis.derived_periods import enabled, try_load

            stored = try_load(symbol, market_db_path(symbol), code, cutoff) if enabled() else None
            if stored is not None:
                frame, last_hour = stored
                if as_of and pd.Timestamp(as_of).normalize() > last_hour.normalize():
                    raise ValueError("Эта дата позже последней свечи снимка. Текущая котировка не показывается.")
                return frame
        hourly = _read_stored(symbol, "1H")
        if as_of and pd.Timestamp(as_of).normalize() > hourly.index[-1].normalize():
            raise ValueError("Эта дата позже последней свечи снимка. Текущая котировка не показывается.")
        if code == "1H":
            closed = hourly.loc[hourly.index + pd.Timedelta(hours=1) <= cutoff].copy()
            closed["confirmed_at"] = closed.index + pd.Timedelta(hours=1)
            return closed
        result = aggregate_hours(hourly, int(code[:-1]), cutoff=cutoff)
        if enabled() and not result.empty:
            result.attrs["derived_warning"] = "Сохранённый период не удалось подтвердить; свечи собраны из исходных часов."
        return result
    if code == "D":
        return closed_daily(_read_stored(symbol, code), as_of=as_of)
    from analysis.derived_periods import enabled, source_token, try_load

    source_path = market_db_path(symbol) if enabled() else None
    try:
        before = source_token(source_path) if source_path is not None else None
    except OSError:
        before = None
    daily = _read_stored(symbol, "D")
    if before is not None:
        try:
            if source_token(source_path) != before:
                before = None
        except OSError:
            before = None
    cutoff = intraday_cutoff(as_of)
    if as_of:
        stamp = pd.Timestamp(as_of)
        if pd.isna(stamp) or stamp.tzinfo is not None:
            raise ValueError("Укажите московскую дату или местное время без часового пояса.")
        if stamp.normalize() > cutoff.normalize():
            raise ValueError("Эта дата позже последней свечи снимка. Текущая котировка не показывается.")
    daily = closed_daily(daily, as_of=as_of)
    if daily.empty:
        return daily
    complete_to = cutoff.normalize()
    last_source_day = pd.Timestamp(daily.index[-1]).normalize()
    if last_source_day + pd.Timedelta(days=1) >= complete_to:
        period_cutoff = cutoff
        tail_unconfirmed = False
    else:
        period_cutoff = _confirmed_closed_tail(symbol, last_source_day, complete_to)
        tail_unconfirmed = period_cutoff < complete_to
    stored = try_load(symbol, source_path, code, period_cutoff) if before is not None else None
    if stored is not None:
        try:
            if source_token(source_path) != before:
                stored = None
        except OSError:
            stored = None
    if stored is not None:
        result = stored[0]
    elif code == "W":
        result = calendar_weeks(daily, cutoff=period_cutoff)
    else:
        result = monthly_from_daily(daily, cutoff=period_cutoff)
    if stored is None and enabled() and not result.empty:
        result.attrs["derived_warning"] = "Сохранённый период не удалось подтвердить; свечи собраны из исходных дневных данных."
    if tail_unconfirmed:
        result.attrs["source_tail_warning"] = (
            f"В выбранном срезе последняя дневная свеча — {last_source_day.strftime('%d.%m.%Y')}. "
            "После неё полнота данных не подтверждена; последние периоды могут отсутствовать."
        )
    return result


def display_window(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    """Окно экрана. Полный ряд для расчёта этим окном не заменяется."""
    code = normalize_period(period)
    if frame.empty:
        return frame
    if code == "all":
        return frame
    start = frame.index[-1] - PERIODS[code]
    shown = frame.loc[frame.index >= start]
    return shown if len(shown) else frame.tail(1)


def display_page(frame: pd.DataFrame, period: str, page: int = 0) -> tuple[pd.DataFrame, dict]:
    """Окно показа делится на части; полный ряд расчёта остаётся прежним."""
    if page < 0:
        raise ValueError("Номер части графика не может быть отрицательным.")
    window = display_window(frame, period)
    total = len(window)
    pages = max(1, (total + DISPLAY_PAGE_BARS - 1) // DISPLAY_PAGE_BARS)
    selected = min(int(page), pages - 1)
    end = max(0, total - selected * DISPLAY_PAGE_BARS)
    start = max(0, end - DISPLAY_PAGE_BARS)
    shown = window.iloc[start:end]
    info = {
        "page": selected,
        "pages": pages,
        "bars": len(shown),
        "period_bars": total,
        "start": str(shown.index[0]) if len(shown) else None,
        "end": str(shown.index[-1]) if len(shown) else None,
        "has_older": selected + 1 < pages,
        "has_newer": selected > 0,
    }
    return shown, info
