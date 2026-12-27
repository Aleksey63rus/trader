"""График свечей, объёма и волновых ориентиров. Рабочий режим читает сохранённый OHLCV."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from copy import deepcopy

from analysis.atr_stable import find_swings_stable
from analysis.chart_figure import add_recent_count, build_figure, price_unit
from analysis.te_checklist import checklist_note
from analysis.chart_history import (
    PERIOD_LABELS,
    DISPLAY_PAGE_BARS,
    TIMEFRAMES,
    degree_for_timeframe,
    display_page,
    display_window,
    load_chart_frame,
    monthly_from_daily,
    normalize_period,
    normalize_timeframe,
    _read_stored,
    display_turnover,
    incomplete_month_for_display,
)
from analysis.wave_chain import higher_note, higher_timeframe_code
from web.wave_review import daily_comparison, history_notes, reviewed_chains as prior_chains
from analysis.chart_overlay import alternation_note, projected_leg, volume_note
from analysis.harmony_te import harmony_note, opportunity_note
from analysis.chart_review import (
    channel_lines,
    combination_notes,
    degree_ru,
    discriminator_note,
    parallel_readings,
    previous_prefix,
    rank_reason,
    stability_note,
    truncation_note,
)
from analysis.count_engine import LAST_BEST_CORRECTION, LAST_SEARCH, analyze, clear_htf_cache, prepare_search, publish_from_search
from analysis.data_fingerprint import data_slice_id
from analysis.combination_te import find_combinations
from analysis.contour import FROZEN_DETAIL, is_active, is_frozen, is_stored
from analysis.data_times import calculation_stamp, series_times
from analysis.history import bad_ohlc_dates, last_bar_is_open, market_db_path, normalize_symbol, snapshot_path
from analysis.versions import cache_version_token, current_versions
from market_sessions.known_gaps import known_gap_notes
from web.wave_points import describe_wave_points
from web.wave_nesting import explain_nesting, nesting_note
from analysis.analysis_cache_v2 import load_cached_analysis, save_cached_analysis
from analysis.event_research import code_fingerprint
from analysis.jobs import remember, run_once, status as job_status
from analysis.labels_ru import direction_ru, pattern_ru
from analysis.market_periods import calendar_weeks, closed_daily, moscow_now
from analysis.models import WaveCount
from analysis.recent_wave import analyze_recent_wave
from analysis.search_explain import explain_search
from analysis.mtf import htf_alignment
from analysis.scenario_panel import build_scenario_panel
from analysis.swing_detector import find_swings
from config import RULES_VERSION
from scenario_journal.reconstruction import get_reconstruction

log = logging.getLogger("investor.web")
_ANALYSIS_LOCK = threading.Lock()
_USER_LOCK = threading.Lock()
_USER_ANALYSIS = 0
_EXTRA_CACHE: dict[str, dict] = {}
_CHAIN_CACHE: dict[str, list] = {}
_HIGHER_NOT_GIVEN = object()
_REQUEST_DIGESTS: ContextVar[dict | None] = ContextVar("investor_request_digests", default=None)
# Пространство кэша соответствует версии исходников при запуске процесса.
_ANALYSIS_CODE_FINGERPRINT = hashlib.sha256(
    code_fingerprint().encode("ascii") + Path(__file__).read_bytes()
).hexdigest()

router = APIRouter(prefix="/chart", tags=["chart"])
TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "templates")


def _request_scoped_digests(function):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        token = _REQUEST_DIGESTS.set({})
        try:
            return await function(*args, **kwargs)
        finally:
            _REQUEST_DIGESTS.reset(token)
    return wrapped


def _slice_id(frame: pd.DataFrame) -> str:
    """В рамках запроса один и тот же прочитанный ряд не хешируется повторно."""
    cache = _REQUEST_DIGESTS.get()
    if cache is None:
        return data_slice_id(frame)
    key = id(frame)
    cached = cache.get(key)
    if cached is not None and cached[0] is frame:
        return cached[1]
    value = data_slice_id(frame)
    # Запрос использует собственные кадры только для чтения. Ссылки живут до его конца.
    cache[key] = (frame, value)
    return value


def _bad_choice(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _as_of_frame(history: pd.DataFrame, as_of: str | None) -> pd.DataFrame:
    if not as_of:
        return history
    try:
        stamp = pd.Timestamp(as_of)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Выберите дату в формате ГГГГ-ММ-ДД.") from exc
    date_only = stamp == stamp.normalize() and "T" not in as_of and " " not in as_of.strip()
    end = stamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1) if date_only else stamp
    prefix = history.loc[:end]
    if prefix.empty:
        raise HTTPException(status_code=404, detail="На эту дату в истории инструмента ещё нет свечей.")
    if stamp.normalize() > pd.Timestamp(history.index[-1]).normalize():
        raise HTTPException(status_code=400, detail="Эта дата позже последней свечи снимка. Текущая котировка не показывается.")
    return prefix


def _higher_timeframe(symbol: str, timeframe: str, history: pd.DataFrame):
    from analysis.derived_periods import enabled, try_calendar_for_daily

    if timeframe in {"1H", "2H", "4H", "8H", "D"}:
        daily = history if timeframe == "D" else load_chart_frame(symbol, "D")
        if timeframe != "D":
            # Дневная свеча с отметкой 00:00 содержит весь день и не известна
            # внутри него. До подтверждения закрытия используем предыдущие дни.
            end = history["confirmed_at"].iloc[-1] if "confirmed_at" in history else history.index[-1]
            intraday_date = pd.Timestamp(end).normalize()
            daily = daily.loc[daily.index < intraday_date]
        cutoff = pd.Timestamp(daily.index[-1]).normalize() + pd.Timedelta(days=1) if len(daily) else None
        observed = daily.attrs.get("chart_daily_cutoff", cutoff) if timeframe == "D" else cutoff
        # В выходной без сделок календарная неделя может завершиться после
        # последней дневной свечи. Для такой границы используем только этот ряд.
        stored = None
        if cutoff is not None and observed == cutoff and enabled():
            stored = try_calendar_for_daily(symbol, market_db_path(symbol), "W", daily, cutoff, build=False)
        weekly = stored[0] if stored is not None else calendar_weeks(daily, cutoff=observed)
        return weekly if len(weekly) else None
    if timeframe == "W":
        cutoff = pd.Timestamp(history.index[-1]).normalize() + pd.Timedelta(days=1)
        daily = closed_daily(load_chart_frame(symbol, "D"), now=cutoff)
        stored = try_calendar_for_daily(symbol, market_db_path(symbol), "M", daily, cutoff, build=False) if enabled() else None
        monthly = stored[0] if stored is not None else monthly_from_daily(daily, cutoff=cutoff)
        return monthly if len(monthly) else None
    return None


def _analysis_key(symbol: str, timeframe: str, history: pd.DataFrame, *, higher=_HIGHER_NOT_GIVEN) -> str:
    if higher is _HIGHER_NOT_GIVEN:
        higher = _higher_timeframe(symbol, timeframe, history)
    higher_id = None if higher is None else _slice_id(higher)
    return json.dumps(
        ["chart-analysis-v2", symbol.upper(), timeframe, _slice_id(history), higher_id,
         RULES_VERSION, cache_version_token(), _ANALYSIS_CODE_FINGERPRINT],
        ensure_ascii=True, separators=(",", ":"),
    )


def _analysis_view_id(symbol: str, timeframe: str, history: pd.DataFrame, higher=_HIGHER_NOT_GIVEN) -> str:
    key = _analysis_key(symbol, timeframe, history, higher=higher)
    warnings = known_gap_notes(symbol, history, market_db_path(symbol))
    if history.attrs.get("source_tail_warning"):
        warnings = [*warnings, history.attrs["source_tail_warning"]]
    fields = [name for name in ("source", "source_hours", "period_end", "confirmed_at", "shortened", "bad_source_bars")
              if name in history.columns]
    metadata = hashlib.sha256(json.dumps(fields).encode("utf-8"))
    if fields:
        metadata.update(pd.util.hash_pandas_object(history[fields], index=True).to_numpy().tobytes())
    raw = json.dumps([key, warnings, metadata.hexdigest()], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def analyze_history(symbol: str, history: pd.DataFrame, timeframe: str = "D", *, background: bool = False):
    # Один и тот же старший срез участвует в ключе, расчёте и возвращаемом результате.
    higher = _higher_timeframe(symbol, timeframe, history)
    key = _analysis_key(symbol, timeframe, history, higher=higher)
    reused = job_status(key).get("status") == "done"
    if not reused:
        cached = load_cached_analysis(key)
        if cached is not None:
            remember(
                key,
                {
                    "counts": cached["counts"],
                    "higher": higher,
                    "found": cached["found"],
                    "higher_count": cached["higher_count"],
                    "extra": {**(cached["extra"] or {}), "_from_cache": True},
                },
            )

    def worker():
        global _USER_ANALYSIS
        if background:
            while True:
                with _USER_LOCK:
                    if _USER_ANALYSIS == 0:
                        break
                threading.Event().wait(0.2)
        else:
            with _USER_LOCK:
                _USER_ANALYSIS += 1
        try:
            with _ANALYSIS_LOCK:
                clear_htf_cache()
                degree = degree_for_timeframe(timeframe)
                higher_code = higher_timeframe_code(timeframe) or "W"
                prepared = prepare_search(
                    history,
                    symbol=symbol,
                    timeframe=timeframe,
                    degree=degree,
                    htf_df=higher,
                    htf_timeframe=higher_code,
                    htf_degree=degree_for_timeframe(higher_code),
                    htf_asof=history.attrs.get("chart_daily_cutoff") if timeframe == "D" else None,
                )
                if prepared is None:
                    counts = analyze(history, symbol=symbol, timeframe=timeframe, degree=degree, htf_df=higher)
                    found = []
                    higher_count = None
                else:
                    counts = publish_from_search(prepared)
                    found = prepared["found"]
                    higher_count = prepared["htf_count"]
                extra = deepcopy(LAST_BEST_CORRECTION)
                extra["_search_report"] = deepcopy(LAST_SEARCH) if prepared is not None else None
                extra["_calculated_at"] = str(pd.Timestamp.now(tz="Europe/Moscow").tz_localize(None))
                extra["_from_cache"] = False
                result = {
                    "counts": counts,
                    "higher": higher,
                    "found": found,
                    "higher_count": higher_count,
                    "extra": extra,
                }
                save_cached_analysis(key, result)
                return result
        finally:
            if not background:
                with _USER_LOCK:
                    _USER_ANALYSIS -= 1

    job = run_once(key, worker)
    if job.get("status") == "running":
        raise HTTPException(status_code=503, detail="Расчёт ещё не готов. Повторите запрос.")
    if job.get("status") != "done":
        raise HTTPException(status_code=500, detail="Расчёт не завершился. Повторите запрос.")
    extra = dict(job["result"]["extra"] or {})
    stamp = {
        "_calculated_at": extra.get("_calculated_at"),
        "_from_cache": True if reused else extra.get("_from_cache"),
    }
    _ANALYSIS_TIMING[key] = stamp
    extra.pop("_calculated_at", None)
    extra.pop("_from_cache", None)
    extra.pop("_search_report", None)
    LAST_BEST_CORRECTION.clear()
    LAST_BEST_CORRECTION.update(extra)
    return job["result"]["counts"], job["result"]["higher"]


def analyze_found(symbol: str, history: pd.DataFrame, timeframe: str = "D"):
    counts, higher = analyze_history(symbol, history, timeframe)
    key = _analysis_key(symbol, timeframe, history, higher=higher)
    job = run_once(key, lambda: {"counts": counts, "higher": higher, "found": [], "higher_count": None, "extra": {}})
    result = job.get("result") or {}
    return counts, higher, result.get("found") or []


def analyze_chart(symbol: str, history: pd.DataFrame, timeframe: str = "D"):
    counts, higher, found = analyze_found(symbol, history, timeframe)
    key = _analysis_key(symbol, timeframe, history, higher=higher)
    job = run_once(key, lambda: {"higher_count": None})
    return counts, higher, found, (job.get("result") or {}).get("higher_count")


def load_symbol_frame(symbol: str, bars: int = 220):
    history = load_chart_frame(normalize_symbol(symbol), "D")
    shown = history.tail(max(1, int(bars)))
    return shown, f"{normalize_symbol(symbol)} · MOEX ISS sqlite"


def _require_working_symbol(symbol: str) -> str:
    try:
        ticker = normalize_symbol(symbol)
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    if not is_active(ticker):
        detail = FROZEN_DETAIL if is_frozen(ticker) or is_stored(ticker) else "Этого инструмента нет в рабочем списке."
        raise HTTPException(status_code=404, detail=detail)
    return ticker


_ANALYSIS_TIMING: dict[str, dict] = {}


def _analysis_timing(symbol: str, timeframe: str, history: pd.DataFrame, higher) -> dict:
    extra = dict(_ANALYSIS_TIMING.get(_analysis_key(symbol, timeframe, history, higher=higher)) or {})
    times = series_times(symbol, history, timeframe=timeframe)
    stamp = calculation_stamp(extra.get("_calculated_at"), from_cache=extra.get("_from_cache"))
    return {**times, **stamp, "versions": current_versions()}


def _search_explanation(symbol: str, timeframe: str, history: pd.DataFrame, higher, counts) -> dict:
    key = _analysis_key(symbol, timeframe, history, higher=higher)
    job = job_status(key)
    result = job.get("result") or {}
    report = (result.get("extra") or {}).get("_search_report")
    explanation = explain_search(report, counts)
    if timeframe == "D":
        explanation["daily_comparison"] = daily_comparison(counts, history, report)
        explanation["wave_trials"] = bool(report and explanation["daily_comparison"] and result.get("found"))
    return explanation


def _load(symbol: str, timeframe: str, as_of: str | None) -> tuple[pd.DataFrame, str]:
    try:
        code = normalize_timeframe(timeframe)
        ticker = _require_working_symbol(symbol)
    except HTTPException:
        raise
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    try:
        history = load_chart_frame(ticker, code, as_of=None if code == "D" else as_of)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Для этого инструмента нет сохранённой истории.") from exc
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    if history.empty:
        raise HTTPException(status_code=404, detail="На эту дату закрытых свечей выбранного интервала нет.")
    if code == "D":
        if as_of and ("T" in as_of or " " in as_of.strip()):
            _as_of_frame(history, as_of)  # проверяем дату относительно полного закрытого ряда
            stamp = pd.Timestamp(as_of)
            history = history.loc[history.index < stamp.normalize()]
            if history.empty:
                raise HTTPException(status_code=404, detail="На это время закрытых дневных свечей нет.")
            history.attrs["chart_daily_cutoff"] = stamp
            return history, code
        prefix = _as_of_frame(history, as_of)
        if as_of:
            prefix.attrs["chart_daily_cutoff"] = pd.Timestamp(as_of).normalize() + pd.Timedelta(days=1)
        return prefix, code
    return history, code


def _primary(counts):
    return next((item for item in counts if item.role == "primary"), None)


def _channel_note(counts, history) -> str:
    primary = _primary(counts)
    if primary is not None and channel_lines(primary, history) is not None:
        return ""
    if any(channel_lines(item, history) is not None for item in counts):
        return "Канал 2–4 есть у другого варианта. У основного счёта волн 2 и 4 ещё нет."
    return "Канал 2–4 появится, когда будут волны 2 и 4."


def _four_hour_context(symbol: str, daily: pd.DataFrame):
    try:
        # Пересобираем группы строго на конец выбранного дня: поздние часы не
        # должны менять состав короткой группы или попадать в прошлый разбор.
        return load_chart_frame(symbol, "4H", as_of=str(pd.Timestamp(daily.index[-1]).date()))
    except (FileNotFoundError, ValueError):
        return None


def _nest_4h(symbol: str, daily: pd.DataFrame, primary, *, hourly=_HIGHER_NOT_GIVEN) -> str:
    if hourly is _HIGHER_NOT_GIVEN:
        hourly = _four_hour_context(symbol, daily)
    if hourly is None:
        return "Ряда 4 часа для сравнения направлений на эту дату нет."
    if hourly.empty:
        return "На эту дату ряда 4 часа нет."
    counts, _higher = analyze_history(symbol, hourly, "4H")
    nested = _primary(counts)
    if nested is None or nested.status == "unlabeled":
        return "На 4 часах подходящая модель пока не найдена."
    if primary is None or primary.status == "unlabeled":
        comparison = "Сравнить с дневным счётом пока нельзя: он не найден."
    elif nested.direction == primary.direction:
        comparison = "Направление совпадает с дневным счётом."
    else:
        comparison = "Направление не совпадает с дневным счётом."
    alignment = htf_alignment(nested, primary)
    if alignment is None:
        slot_note = "Для проверки места четырёхчасовой модели внутри дневной волны недостаточно данных."
    elif alignment == 1.0:
        slot_note = "По упрощённой проверке даты и роли дневной волны модели совместимы."
    else:
        slot_note = "Упрощённая проверка даты или роли дневной волны выявила несоответствие."
    short_note = ""
    if "shortened" in hourly:
        short_note = f" Коротких частей в 4-часовом ряду: {int(hourly['shortened'].sum())} из {len(hourly)}; они считаются отдельными свечами."
    details = nesting_note(explain_nesting(nested, primary))
    return (
        f"4 часа: {pattern_ru(nested.pattern)}, волна {nested.current_wave}, {direction_ru(nested.direction)}. "
        f"{comparison} {slot_note} {details} Сравнение направлений не подтверждает вложенность волн; "
        "внутренняя структура полностью не проверена. "
        f"Короткие завершённые части сессий сохранены в четырёхчасовом ряду.{short_note}"
    )


def _cached_chains(symbol: str, history: pd.DataFrame, timeframe: str, period: str, counts, found, *, shown=None) -> list:
    if not counts:
        return []
    if shown is None:
        shown = display_window(history, period)
    left = str(shown.index[0]) if len(shown) else ""
    # При смене старшего ряда в ходе запроса результат самого счёта тоже
    # входит в ключ пояснений, чтобы не соединить разные варианты.
    # Сериализуем поля напрямую: dataclasses.asdict делал глубокую копию
    # тысяч вариантов при каждом показе, хотя для отпечатка она не нужна.
    def json_value(value):
        return vars(value) if isinstance(value, WaveCount) else str(value)

    readings = [counts, found or []]
    readings_id = hashlib.sha256(json.dumps(readings, sort_keys=True, default=json_value).encode("utf-8")).hexdigest()
    key = f"{_analysis_key(symbol, timeframe, history)}:{period}:{left}:{readings_id}"
    cached = _CHAIN_CACHE.get(key)
    if cached is not None:
        return cached
    chains = prior_chains(
        counts,
        found or [],
        history=history,
        symbol=symbol,
        timeframe=timeframe,
        display_left=shown.index[0] if len(shown) else None,
    )
    _CHAIN_CACHE[key] = chains
    return chains


def _higher_markup(symbol: str, timeframe: str, higher_frame, display_left):
    code = higher_timeframe_code(timeframe)
    if code is None or higher_frame is None or len(higher_frame) == 0:
        return None, []
    counts, _nested, found, _count = analyze_chart(symbol, higher_frame, code)
    primary = next((item for item in counts if item.status != "unlabeled"), None)
    if primary is None:
        return None, []
    chain = prior_chains(
        [primary],
        found,
        history=higher_frame,
        symbol=symbol,
        timeframe=code,
        display_left=display_left,
    )[0]
    return primary, chain


def _review(
    history: pd.DataFrame,
    timeframe: str,
    counts,
    found,
    higher_count=None,
    period: str = "1y",
    symbol: str = "",
    higher_prior=None,
    swings=None,
    shown=None,
) -> dict:
    primary = _primary(counts)
    alternate = next((item for item in counts if item.role == "alternate"), None)
    if swings is None:
        swings = find_swings(history.reset_index(names="datetime"))
    if shown is None:
        shown = display_window(history, period)
    chains = _cached_chains(symbol, history, timeframe, period, counts, found, shown=shown)
    return {
        "degree": (
            f"Степень на этом интервале: {degree_ru(primary.degree)}. "
            "Движущие волны подписаны цифрами, коррекции — буквами; цвет подписи отличает степень."
            if primary is not None
            else "Степень не указана."
        ),
        "checklist": checklist_note(
            primary if primary is not None and primary.status != "unlabeled" else next((item for item in counts if item.role == "rejected"), primary)
        ),
        "rank_reason": rank_reason(primary, alternate),
        "truncation": truncation_note(primary) if primary is not None else "",
        "stability": "",
        "parallel": parallel_readings(found),
        "discriminator": discriminator_note(found, primary),
        "combinations": combination_notes(swings),
        "nest_4h": "" if timeframe == "D" else "Сравнение направлений 4 часа и дня показано на дневном графике.",
        "channel": _channel_note(counts, history),
        "atr_note": "Экранный зигзаг использует устойчивый ATR: одна резкая свеча не раздувает порог. Волновой счёт остаётся на рабочем ATR движка.",
        **history_notes(chains, higher_prior, shown.index[0] if len(shown) else None),
        "higher_timeframe": higher_note(higher_count, timeframe),
        "window": opportunity_note(primary, higher_count, history),
    }


def _review_extra(symbol: str, history: pd.DataFrame, timeframe: str, counts, *, hourly=_HIGHER_NOT_GIVEN) -> dict:
    primary = _primary(counts)
    swings = find_swings(history.reset_index(names="datetime"))
    previous = None
    prefix = previous_prefix(history, swings)
    if prefix is not None:
        previous_counts, _higher = analyze_history(symbol, prefix, timeframe)
        previous = _primary(previous_counts)
    nest = _nest_4h(symbol, history, primary, hourly=hourly) if timeframe == "D" else "Сравнение направлений 4 часа и дня показано на дневном графике."
    return {
        "stability": stability_note(primary, previous),
        "nest_4h": nest,
    }


def _combination_overlay(history: pd.DataFrame, swings=None) -> dict | None:
    if swings is None:
        swings = find_swings(history.reset_index(names="datetime"))
    found = find_combinations(swings, limit=1)
    if not found:
        return None
    item = dict(found[0])
    item["start"] = str(item.get("start") or "")[:10]
    item["end"] = str(item.get("end") or "")[:10]
    item["points"] = [
        {"timestamp": str(point.get("timestamp") or "")[:19], "price": float(point["price"])}
        for point in item.get("points") or []
    ]
    return item


def _chart_figure(
    symbol: str,
    history: pd.DataFrame,
    code: str,
    period: str,
    counts,
    source: str,
    found=None,
    higher_count=None,
    higher_prior=None,
    combination_swings=None,
    page: int = 0,
    candles_only: bool = False,
    recent_candidate: WaveCount | None = None,
    as_of: str | None = None,
) -> dict:
    shown, page_info = display_page(history, period, page)
    daily = None
    if code in {"W", "M"} and source == "MOEX ISS sqlite":
        try:
            daily = _read_stored(symbol, "D")
        except (FileNotFoundError, OSError):
            pass
    turnover = display_turnover(history, code, daily)
    partial_month = (incomplete_month_for_display(daily, history, now=moscow_now())
                     if code == "M" and daily is not None and as_of is None and page_info["page"] == 0 else None)
    display_hash = hashlib.sha256(b"chart-turnover-and-open-month-v1\n")
    display_hash.update(pd.util.hash_pandas_object(turnover, index=True).to_numpy().tobytes())
    display_hash.update(json.dumps(partial_month, sort_keys=True, default=str).encode("utf-8"))
    swings = [] if candles_only else find_swings_stable(history.reset_index(names="datetime"))
    chains = _cached_chains(symbol, history, code, period, counts, found or [], shown=shown)
    figure = build_figure(
        symbol,
        shown,
        history,
        counts,
        swings,
        source=source,
        open_bar=bool(partial_month) or last_bar_is_open(history, code),
        combination=_combination_overlay(history, combination_swings) if counts else None,
        prior=chains,
        higher_count=higher_count,
        higher_prior=higher_prior,
        extend_prior=page_info["pages"] == 1,
        max_display_bars=DISPLAY_PAGE_BARS,
        partial_month=partial_month,
        turnover=turnover,
    )
    recent_in_window = add_recent_count(figure, recent_candidate, history)
    notes = _screen_notes(symbol, history, code)
    if partial_month:
        notes["screen_notes"].append(
            f"Незавершённый месяц показан только на графике по сохранённым дневным данным по {partial_month['last_day']}; "
            "последний день может быть незакрытым. В расчёт волн и сценариев эта свеча не входит."
        )
    if page_info["pages"] > 1:
        notes["screen_notes"].append(
            "Выбранный период разделён на части для показа. Кнопки под графиком открывают более ранние или поздние свечи. "
            "Разметка строится по полной доступной истории, а не на конец показанной части."
        )
    outside = bool((figure.layout.meta or {}).get("count_outside_window"))
    if outside:
        notes["screen_notes"] = list(notes["screen_notes"]) + [
            "Часть размеченных волн основного счёта лежит вне выбранного окна. Расчёт при этом использует всю доступную историю."
        ]
    figure.update_layout(
        meta={
            "data_slice_id": _slice_id(history),
            "display_snapshot_id": display_hash.hexdigest(),
            "symbol": symbol.upper(),
            "timeframe": code,
            "zero_volume": bool((figure.layout.meta or {}).get("zero_volume")),
            "count_outside_window": outside,
            "fib_measurement": (figure.layout.meta or {}).get("fib_measurement"),
            "recent_in_window": recent_in_window,
            "chain_stops": [getattr(chain, "stop", "") for chain in chains],
            **history_notes(chains, higher_prior, shown.index[0] if len(shown) else None),
            "display_bars": int((figure.layout.meta or {}).get("display_bars", len(shown))),
            "partial_month": (figure.layout.meta or {}).get("partial_month"),
            "turnover_available": (figure.layout.meta or {}).get("turnover_available", 0),
            "turnover_missing": (figure.layout.meta or {}).get("turnover_missing", 0),
            "window_page": page_info,
            **notes,
        }
    )
    return json.loads(figure.to_json())


def _recent_for_chart(history: pd.DataFrame, code: str, found: list[WaveCount]) -> dict | None:
    if code not in {"1H", "2H", "4H", "8H"}:
        return None
    return analyze_recent_wave(history, found)


def _recent_public(result: dict | None, history: pd.DataFrame, code: str) -> dict | None:
    if result is None:
        return None
    public = {key: result[key] for key in ("policy", "state", "latest_swing", "last_bar", "eligible", "inspected", "inspect_cap")}
    public["ambiguous_swing"] = result.get("ambiguous_swing")
    count = result["candidate"]
    public["candidate"] = None
    if count is not None:
        groups = describe_wave_points([count], history, code)
        public["candidate"] = {
            "pattern": count.pattern, "pattern_label": pattern_ru(count.pattern),
            "direction": count.direction, "direction_label": direction_ru(count.direction),
            "current_wave": count.current_wave, "structure_confirmed": count.structure_confirmed,
            "checklist_verdict": count.checklist_verdict, "rule_results": count.rule_results,
            "points": groups[0]["points"] if groups else [],
        }
    return public


def _ru_day(value: str) -> str:
    text = str(value or "")[:10]
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return f"{text[8:10]}.{text[5:7]}.{text[0:4]}"
    return text


def _screen_notes(symbol: str, history: pd.DataFrame, timeframe: str) -> dict:
    unit = price_unit(symbol, inflected=True)
    bad = bad_ohlc_dates(history)
    open_bar = last_bar_is_open(history, timeframe)
    notes = [
        f"Источник: история Мосбиржи. Цена в {unit}. Ряд без поправок на выплаты.",
    ]
    if history.attrs.get("source_tail_warning"):
        notes.append(history.attrs["source_tail_warning"])
    if history.attrs.get("derived_warning"):
        notes.append(history.attrs["derived_warning"])
    if timeframe == "D":
        notes.append("Дневная свеча допускается к расчёту после окончания её календарного дня по Москве.")
    if "source" in history and history["source"].fillna("").str.contains("finam", case=False).any():
        notes.append("В часовом источнике есть свечи Финама; их происхождение отмечено у соответствующих свечей.")
    if timeframe in {"2H", "4H", "8H"}:
        if "shortened" in history:
            notes.append(
                f"Короткие завершённые части сессий сохранены: {int(history['shortened'].sum())} из {len(history)} свечей. "
                "Они считаются отдельными свечами, поэтому результат может отличаться от равномерного интервала; "
                "разрывы и разные дни не склеиваются."
            )
        else:
            notes.append("Короткие завершённые части сессий сохранены; разрывы и разные дни не склеиваются.")
    if timeframe == "W":
        notes.append("Календарная неделя идёт с понедельника по воскресенье по датам свечей; показываются только завершённые недели.")
        notes.append("Выходная сессия биржи может относиться к следующему торговому дню; здесь используется календарная дата свечи.")
        notes.append("Дни без свечей не заполняются. Отсутствие свечи само по себе не подтверждает, что биржа была закрыта.")
        if "bad_source_bars" in history and int(history["bad_source_bars"].sum()):
            notes.append(f"В исходных дневных данных есть некорректные свечи: {int(history['bad_source_bars'].sum())}. Недельная разметка может быть искажена.")
    if timeframe in {"2H", "4H", "8H", "M"} and "bad_source_bars" in history and int(history["bad_source_bars"].sum()):
        notes.append(
            f"В исходных свечах этого ряда есть нарушения качества: {int(history['bad_source_bars'].sum())}. "
            "Производная свеча сохраняет этот признак; цены источника не исправляются."
        )
    if open_bar:
        notes.append("Последняя свеча выбранного интервала ещё не закрыта и отмечена на графике.")
    if bad:
        notes.append("Некорректные свечи: " + ", ".join(_ru_day(item) for item in bad) + ". Они могут повлиять на разметку.")
    if symbol.upper() == "T":
        notes.extend(known_gap_notes(symbol, history, market_db_path(symbol)))
    return {
        "source_note": notes[0],
        "open_bar": open_bar,
        "bad_ohlc_dates": bad,
        "screen_notes": notes,
        "unit": unit,
    }


def _overlay(counts, history) -> dict:
    primary = next((item for item in counts if item.role == "primary"), None)
    if primary is None or primary.status == "unlabeled":
        return {
            "alternation": "Подходящая модель пока не найдена.",
            "harmony": "",
            "visible": "",
            "volume": volume_note(primary, history) if primary is not None else "Ряд объёма отсутствует.",
            "projection": [],
            "projection_note": "",
        }
    visible = ""
    if primary.pattern == "impulse":
        visible = next((item for item in primary.position_evidence if "видимых волн" in item or "палка" in item), "")
    return {
        "alternation": alternation_note(primary),
        "harmony": harmony_note(primary),
        "visible": visible,
        "volume": volume_note(primary, history),
        "projection": projected_leg(primary),
        "projection_note": (
            "Пунктир показывает примерное продолжение волны по сетке проекта. "
            "Это ориентир, а не обязательная цель."
            if projected_leg(primary)
            else ""
        ),
    }


def _demo_history(bars: int) -> pd.DataFrame:
    n = max(80, min(bars, 2000))
    close = pd.Series(range(n), dtype=float) + 100.0
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": close * 10,
        },
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )


@router.get("/{symbol}/candles")
async def chart_candles(
    symbol: str,
    bars: int = 220,
    demo: int = 0,
    as_of: str | None = None,
    tf: str = "D",
    period: str = "1y",
    page: int = Query(default=0, ge=0, le=1000000),
) -> JSONResponse:
    _require_working_symbol(symbol)
    try:
        period_code = normalize_period(period)
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    if demo == 1:
        history = _demo_history(bars)
        code = "D"
        source = "демо-свечи, не рыночные данные"
    else:
        history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
        source = "MOEX ISS sqlite"
    figure = await asyncio.to_thread(lambda: _chart_figure(symbol, history, code, period_code, [], source,
                                                           page=page, candles_only=demo != 1, as_of=as_of))
    return JSONResponse(content=figure)


@router.get("/{symbol}/data")
async def chart_data(
    symbol: str,
    bars: int = 220,
    demo: int = 0,
    as_of: str | None = None,
    tf: str = "D",
    period: str = "1y",
    page: int = Query(default=0, ge=0, le=1000000),
) -> JSONResponse:
    _require_working_symbol(symbol)
    try:
        period_code = normalize_period(period)
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    if demo == 1:
        history = _demo_history(bars)
        source = "демо-свечи, не рыночные данные"
        counts = await asyncio.to_thread(lambda: analyze(history, symbol=symbol, timeframe="D", htf_df=None))
        code = "D"
        found, higher_count, higher_prior = [], None, []
        recent = None
    else:
        history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
        counts, higher, found, higher_count = await asyncio.to_thread(analyze_chart, symbol, history, code)
        recent = await asyncio.to_thread(_recent_for_chart, history, code, found)
        source = "MOEX ISS sqlite"
        shown, _page_info = display_page(history, period_code, page)
        higher_count, higher_prior = await asyncio.to_thread(
            _higher_markup, symbol, code, higher, shown.index[0] if len(shown) else None,
        )
    figure = await asyncio.to_thread(
        lambda: _chart_figure(symbol, history, code, period_code, counts, source, found, higher_count, higher_prior,
                              page=page, recent_candidate=recent["candidate"] if recent else None, as_of=as_of),
    )
    return JSONResponse(content=figure)


@router.get("/{symbol}/analysis")
@_request_scoped_digests
async def chart_analysis(
    symbol: str,
    bars: int = 220,
    demo: int = 0,
    as_of: str | None = None,
    tf: str = "D",
    period: str = "1y",
    page: int = Query(default=0, ge=0, le=1000000),
) -> JSONResponse:
    if demo == 1:
        raise HTTPException(status_code=400, detail="демо-ряд не используется в аналитическом срезе")
    try:
        period_code = normalize_period(period)
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
    counts, higher, found, higher_count = await asyncio.to_thread(analyze_chart, symbol, history, code)
    recent = await asyncio.to_thread(_recent_for_chart, history, code, found)
    view_id = _analysis_view_id(symbol, code, history, higher)
    shown, page_info = display_page(history, period_code, page)
    higher_count, higher_prior = await asyncio.to_thread(
        _higher_markup, symbol, code, higher, shown.index[0] if len(shown) else None,
    )
    snapshot = f"{symbol.upper()}:{code}:{_slice_id(history)[:16]}:{RULES_VERSION}"
    higher_bars = 0 if higher is None else int(len(higher))
    panel = None
    reconstruction = None
    if code == "D":
        quality_notes = known_gap_notes(symbol, history, market_db_path(symbol))
        panel, reconstruction = await asyncio.to_thread(
            get_reconstruction, symbol, history, quality_notes,
            lambda: build_scenario_panel(symbol=symbol, frame=history, counts=counts,
                                         snapshot=snapshot, weekly_bars=higher_bars),
        )
    swings = await asyncio.to_thread(lambda: find_swings(history.reset_index(names="datetime")))
    figure = await asyncio.to_thread(
        lambda: _chart_figure(symbol, history, code, period_code, counts, "MOEX ISS sqlite", found, higher_count,
                              higher_prior, swings, page=page, recent_candidate=recent["candidate"] if recent else None, as_of=as_of),
    )
    if view_id != _analysis_view_id(symbol, code, history, higher):
        view_id = None
    figure["layout"]["meta"]["analysis_id"] = view_id
    screen = _screen_notes(symbol, history, code)
    figure_notes = ((figure.get("layout") or {}).get("meta") or {}).get("screen_notes") or []
    screen["screen_notes"] = list(screen["screen_notes"]) + [
        note for note in figure_notes if note not in screen["screen_notes"]
    ]
    combinations = find_combinations(swings)
    combination_items = [
        {
            "text": note,
            "start": str(item.get("start") or "")[:10],
            "end": str(item.get("end") or "")[:10],
        }
        for item, note in zip(combinations, combination_notes(swings))
        if item.get("start")
    ]
    overlay_combination = None
    top = find_combinations(swings, limit=1)
    if top:
        item = dict(top[0])
        item["start"] = str(item.get("start") or "")[:10]
        item["end"] = str(item.get("end") or "")[:10]
        item["points"] = [
            {"timestamp": str(point.get("timestamp") or "")[:19], "price": float(point["price"])}
            for point in item.get("points") or []
        ]
        overlay_combination = item
    return JSONResponse(
        content={
            "symbol": symbol.upper(),
            "timeframe": code,
            "timeframe_label": TIMEFRAMES[code],
            "data_snapshot_id": snapshot,
            "data_slice_id": _slice_id(history),
            "analysis_id": view_id,
            "analysis_bars": int(len(history)),
            "display_bars": int(len(shown)),
            "window_page": page_info,
            "analysis_end": str(history.index[-1]),
            "higher_bars": higher_bars,
            "weekly_bars": higher_bars if code == "D" else 0,
            "hypotheses": [item.to_dict() for item in counts],
            "wave_points": describe_wave_points(counts, history, code),
            "search_explanation": _search_explanation(symbol, code, history, higher, counts),
            "recent_wave": _recent_public(recent, history, code),
            "scenario_panel": panel,
            "reconstruction": reconstruction,
            "overlay": _overlay(counts, history),
            "review": {
                **_review(history, code, counts, found, higher_count, period_code, symbol, higher_prior, swings, shown=shown),
                "combination_items": combination_items,
            },
            "figure": figure,
            "combination": overlay_combination,
            **screen,
            **_analysis_timing(symbol, code, history, higher),
        }
    )


@router.get("/{symbol}/figure")
@_request_scoped_digests
async def chart_figure_window(
    symbol: str,
    as_of: str | None = None,
    tf: str = "D",
    period: str = "1y",
    page: int = Query(default=0, ge=0, le=1000000),
) -> JSONResponse:
    try:
        period_code = normalize_period(period)
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
    counts, higher, found, higher_count = await asyncio.to_thread(analyze_chart, symbol, history, code)
    recent = await asyncio.to_thread(_recent_for_chart, history, code, found)
    view_id = _analysis_view_id(symbol, code, history, higher)
    shown, _page_info = display_page(history, period_code, page)
    higher_count, higher_prior = await asyncio.to_thread(
        _higher_markup, symbol, code, higher, shown.index[0] if len(shown) else None,
    )
    figure = await asyncio.to_thread(
        lambda: _chart_figure(symbol, history, code, period_code, counts, "MOEX ISS sqlite", found, higher_count,
                              higher_prior, page=page, recent_candidate=recent["candidate"] if recent else None, as_of=as_of),
    )
    if view_id != _analysis_view_id(symbol, code, history, higher):
        view_id = None
    figure["layout"]["meta"]["analysis_id"] = view_id
    return JSONResponse(content=figure)


@router.get("/{symbol}/review-extra")
async def chart_review_extra(
    symbol: str,
    as_of: str | None = None,
    tf: str = "D",
) -> JSONResponse:
    history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
    hourly = await asyncio.to_thread(_four_hour_context, symbol, history) if code == "D" else None
    hourly_key = (_analysis_view_id(symbol.upper(), "4H", hourly) if hourly is not None and not hourly.empty
                  else "no-4h")
    key = _analysis_key(symbol.upper(), code, history) + ":extra:" + hourly_key
    cached = _EXTRA_CACHE.get(key)
    if cached is not None:
        return JSONResponse(content=cached)
    counts, _higher, _found = await asyncio.to_thread(analyze_found, symbol, history, code)
    extra = await asyncio.to_thread(lambda: _review_extra(symbol, history, code, counts, hourly=hourly))
    # Если данные успели измениться во время расчёта, не сохраняем пояснение
    # под старым ключом; следующий запрос сможет пересчитать его.
    latest_hourly = await asyncio.to_thread(_four_hour_context, symbol, history) if code == "D" else None
    latest_hourly_key = (_analysis_view_id(symbol.upper(), "4H", latest_hourly)
                         if latest_hourly is not None and not latest_hourly.empty else "no-4h")
    if hourly_key == latest_hourly_key and key == _analysis_key(symbol.upper(), code, history) + ":extra:" + latest_hourly_key:
        _EXTRA_CACHE[key] = extra
    return JSONResponse(content=extra)


@router.get("/{symbol}/segment")
async def chart_segment(
    symbol: str,
    start: str,
    end: str,
    tf: str = "D",
    as_of: str | None = None,
) -> JSONResponse:
    history, code = await asyncio.to_thread(_load, symbol, tf, as_of)
    try:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Выберите даты участка в формате ГГГГ-ММ-ДД.") from exc
    if end_ts < start_ts:
        raise HTTPException(status_code=400, detail="Конец участка раньше начала.")
    if end_ts.normalize() > pd.Timestamp(history.index[-1]).normalize():
        raise HTTPException(status_code=400, detail="Конец участка позже последней доступной свечи.")
    date_only = end_ts == end_ts.normalize() and "T" not in end and " " not in end.strip()
    end_bound = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1) if date_only else end_ts
    window = history.loc[start_ts:end_bound]
    if window.empty:
        raise HTTPException(status_code=404, detail="На выбранном участке в истории ещё нет свечей.")
    if len(window) < 30:
        raise HTTPException(status_code=400, detail="На участке меньше 30 свечей. Для проверки правил TE нужен более длинный отрезок.")
    counts, _higher, found = await asyncio.to_thread(analyze_found, symbol, window, code)
    variants = []
    for count in counts:
        if count.status == "unlabeled" or not count.points:
            continue
        variants.append(
            {
                "role": count.role,
                "pattern": pattern_ru(count.pattern),
                "direction": direction_ru(count.direction),
                "degree": degree_ru(count.degree),
                "current_wave": count.current_wave,
                "status": count.status,
                "score": count.score,
            }
        )
    primary = _primary(counts)
    alternate = next((item for item in counts if item.role == "alternate"), None)
    return JSONResponse(
        content={
            "symbol": symbol.upper(),
            "timeframe": code,
            "start": str(pd.Timestamp(window.index[0]).date()),
            "end": str(pd.Timestamp(window.index[-1]).date()),
            "analysis_bars": int(len(window)),
            "variants": variants,
            "rank_reason": rank_reason(primary, alternate),
            "parallel": parallel_readings(found),
            "note": "Участок проверяется только по свечам внутри выбранных дат. Более поздние свечи не участвуют.",
        }
    )


@router.get("/{symbol}/wave-trials", response_class=HTMLResponse)
def chart_wave_trials(
    symbol: str,
    analysis_id: Annotated[str, Query(pattern="^[a-f0-9]{64}$")],
    as_of: str | None = None,
) -> HTMLResponse:
    """Сравнение по запросу. Требует тот же дневной расчёт, который открыт на графике."""
    from web.wave_trials import build_case, render

    ticker = _require_working_symbol(symbol)
    history, code = _load(ticker, "D", as_of)
    higher = _higher_timeframe(ticker, code, history)
    if _analysis_view_id(ticker, code, history, higher) != analysis_id:
        raise HTTPException(409, "Изменились данные или версия расчёта. Обновите график.")
    job = job_status(_analysis_key(ticker, code, history, higher=higher))
    result = job.get("result") or {}
    report = (result.get("extra") or {}).get("_search_report")
    if (job.get("status") != "done" or not report or not result.get("counts")
            or not result.get("found")):
        raise HTTPException(409, "Не сохранился полный расчёт. Откройте дневной график заново.")
    try:
        case = build_case(history, result["counts"], result["found"], report, symbol=ticker,
                          day=str(pd.Timestamp(as_of or history.index[-1]).date()), key=analysis_id, series="chart")
    except ValueError as exc:
        raise HTTPException(409, "Не удалось сверить расчёт с дневными свечами. Обновите график.") from exc
    case["bad"] = bad_ohlc_dates(history)
    case["rebuilt"] = ([str(t.date()) for t in history.index[history["source"].astype(str).str.startswith("built from 1H")]]
                       if "source" in history else [])
    return HTMLResponse(render([case], current_versions()), headers={"Cache-Control": "no-store"})


@router.get("/{symbol}/view", response_class=HTMLResponse)
async def chart_view(request: Request, symbol: str, demo: int = 0):
    try:
        _require_working_symbol(symbol)
    except HTTPException as exc:
        return HTMLResponse(
            "<!doctype html><html lang='ru'><meta charset='utf-8'><title>Контур</title>"
            "<body style='font:16px/1.5 sans-serif;background:#0b1220;color:#e8edf5;padding:24px'>"
            f"<p>{exc.detail}</p><p><a href='/' style='color:#9ec5ff'>На главную</a> · "
            "<a href='/api/archive' style='color:#9ec5ff'>Архивное чтение хранилища</a></p></body></html>",
            status_code=exc.status_code,
        )
    except ValueError as exc:
        raise _bad_choice(exc) from exc
    return TEMPLATES.TemplateResponse(
        request,
        "chart.html",
        {
            "symbol": symbol.upper(),
            "demo": demo,
            "timeframes": TIMEFRAMES,
            "periods": PERIOD_LABELS,
        },
    )
