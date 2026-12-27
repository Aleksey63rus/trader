"""Предыдущие завершённые волны для экрана. Рабочий рейтинг счёта не меняется."""
from __future__ import annotations

import pandas as pd

from analysis.corrections_te import search_corrections
from analysis.diagonal_te import search_diagonals
from analysis.impulse_te import search_impulses
from analysis.indicators import calc_atr
from analysis.chart_history import degree_for_timeframe
from analysis.labels_ru import direction_ru, pattern_ru
from analysis.models import WaveCount
from analysis.swing_detector import find_swings
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK

BLOCKED = {"combination_candidate", "complex_zigzag"}
CANONICAL_POINTS = {
    "impulse": 6,
    "leading_diagonal": 6,
    "ending_diagonal": 6,
    "triangle": 6,
    "zigzag": 4,
    "expanded_flat": 4,
    "running_flat": 4,
    "regular_flat": 4,
    "double_zigzag": 4,
}
HIGHER_TIMEFRAME = {
    "1H": "W",
    "2H": "W",
    "4H": "W",
    "8H": "W",
    "D": "W",
    "W": "M",
}


def higher_timeframe_code(timeframe: str) -> str | None:
    return HIGHER_TIMEFRAME.get(str(timeframe or "").upper())


def _complete(item: WaveCount) -> bool:
    if item.status not in {"complete", "developing"}:
        return False
    if item.pattern in BLOCKED or item.pattern not in CANONICAL_POINTS:
        return False
    if len(item.points) < CANONICAL_POINTS[item.pattern]:
        return False
    if CANONICAL_POINTS[item.pattern] == 4 and len(item.points) > 4:
        return False
    if not (item.status == "complete" or item.current_wave_status == "complete"):
        return False
    from analysis.te_checklist import evaluate_checklist

    return evaluate_checklist(item)["verdict"] != "fail"


def _key(item: WaveCount) -> tuple:
    return (item.pattern, int(item.points[0]["idx"]), int(item.points[-1]["idx"]), item.direction)


def _rank(item: WaveCount) -> tuple:
    canonical = 1 if len(item.points) == CANONICAL_POINTS.get(item.pattern) else 0
    score = -1.0 if item.score is None else float(item.score)
    return (canonical, score, -len(item.points), int(item.points[0]["idx"]))


def _best_connecting(pool: list[WaveCount], end: int, seen: set[tuple], junction: dict | None = None) -> WaveCount | None:
    options = []
    for item in pool:
        if not _complete(item) or _key(item) in seen:
            continue
        if int(item.points[-1]["idx"]) != end or int(item.points[0]["idx"]) >= end:
            continue
        if junction is not None:
            point = item.points[-1]
            if point.get("kind") is not None and junction.get("kind") is not None and point["kind"] != junction["kind"]:
                continue
            if point.get("price") is not None and junction.get("price") is not None and abs(float(point["price"]) - float(junction["price"])) > 1e-9:
                continue
        options.append(item)
    if not options:
        return None
    return max(options, key=_rank)


def _frame(history: pd.DataFrame) -> pd.DataFrame:
    if isinstance(history.index, pd.DatetimeIndex):
        frame = history.reset_index()
        return frame.rename(columns={frame.columns[0]: "datetime"})
    return history.reset_index(drop=True)


def _available_history(history: pd.DataFrame, available_through) -> pd.DataFrame:
    """Префикс по метке последней доступной закрытой свечи; календарных допущений нет."""
    if available_through is None or not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("Нужна дата последней доступной закрытой свечи и временной индекс")
    if not history.index.is_monotonic_increasing or not history.index.is_unique:
        raise ValueError("Временной индекс должен быть упорядочен и не содержать дубликатов")
    stamp = pd.Timestamp(available_through)
    if pd.isna(stamp) or (stamp.tzinfo is None) != (history.index.tz is None):
        raise ValueError("Дата доступности должна иметь тот же часовой пояс, что и ряд")
    if stamp not in history.index:
        raise ValueError("Дата доступности должна совпадать с меткой сохранённой свечи")
    return history.iloc[:int(history.index.get_loc(stamp)) + 1]


def _search_before(history: pd.DataFrame, end_idx: int, *, symbol: str, timeframe: str, degree: str, available_through) -> list[WaveCount]:
    """Ищет до стыка, используя только префикс по метке последней закрытой свечи."""
    frame = _frame(_available_history(history, available_through))
    if end_idx < 0 or end_idx >= len(frame):
        return []
    atr_series = calc_atr(frame, ATR_PERIOD)
    atr = float(atr_series.iloc[-1]) if len(atr_series) and pd.notna(atr_series.iloc[-1]) else None
    def available(point):
        return point.confirmed_idx is not None and 0 <= point.idx <= point.confirmed_idx < len(frame)
    coarse = [point for point in find_swings(frame, lookback=LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER) if point.idx <= end_idx and available(point)]
    fine = [point for point in find_swings(frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER) if available(point)]
    found = search_impulses(coarse, frame, symbol=symbol, timeframe=timeframe, degree=degree, fine_swings=fine, atr=atr)
    found.extend(search_corrections(
        coarse, frame, fine_swings=fine, atr=atr, symbol=symbol, timeframe=timeframe, degree=degree, check_children=False,
    ))
    found.extend(search_diagonals(
        coarse, frame, fine_swings=fine, atr=atr, symbol=symbol, timeframe=timeframe, degree=degree,
    ))
    return [item for item in found if int(item.points[-1]["idx"]) == end_idx and _complete(item)]


def _starts_before(count: WaveCount, display_left) -> bool:
    if display_left is None or not count.points:
        return False
    stamp = count.points[0].get("timestamp")
    if stamp in (None, ""):
        return False
    return pd.Timestamp(stamp) < pd.Timestamp(display_left)


def prior_chain(
    count: WaveCount,
    found: list[WaveCount],
    *,
    history: pd.DataFrame | None = None,
    symbol: str = "",
    timeframe: str = "D",
    degree: str = "intermediate",
    display_left=None,
    extra_limit: int = 0,
    search_cache: dict | None = None,
    available_through=None,
) -> list[WaveCount]:
    """Собирает завершённые модели назад от начала текущего счёта."""
    if count.status == "unlabeled" or not count.points:
        return []
    if extra_limit > 0:
        if history is None:
            raise ValueError("Для дополнительного поиска нужна история")
        if found:
            raise ValueError("Дополнительный поиск принимает только пустой пул: происхождение готовых вариантов не подтверждено")
        available = _available_history(history, available_through)
        from analysis.data_fingerprint import data_slice_id
        cache_context = (symbol, timeframe, degree, data_slice_id(available))
        for point in count.points:
            confirmed = point.get("confirmed_idx")
            idx = int(point["idx"])
            if idx < 0 or idx >= len(available) or confirmed is None or int(confirmed) < idx or int(confirmed) >= len(available):
                raise ValueError("Основной счёт содержит точку без доступного подтверждения")
            if pd.Timestamp(point.get("timestamp")) != available.index[idx]:
                raise ValueError("Дата точки основного счёта не совпадает с доступным рядом")
    chain: list[WaveCount] = []
    pool = list(found or [])
    end = int(count.points[0]["idx"])
    junction = count.points[0]
    seen: set[tuple] = set()
    extra = 0
    cache = search_cache if search_cache is not None else {}
    while len(chain) < 16:
        if chain and _starts_before(chain[-1], display_left):
            break
        pick = _best_connecting(pool, end, seen, junction)
        cache_key = (end, cache_context) if extra_limit > 0 else end
        if pick is None and history is not None and extra < extra_limit and cache_key not in cache:
            cache[cache_key] = _search_before(history, end, symbol=symbol, timeframe=timeframe, degree=degree, available_through=available_through)
            extra += 1
            pool.extend(cache[cache_key])
            pick = _best_connecting(pool, end, seen, junction)
        elif pick is None and cache_key in cache:
            pool.extend(cache[cache_key])
            pick = _best_connecting(pool, end, seen, junction)
        if pick is None:
            break
        chain.append(pick)
        seen.add(_key(pick))
        end = int(pick.points[0]["idx"])
        junction = pick.points[0]
    return chain


def prior_chains(
    counts: list[WaveCount],
    found: list[WaveCount],
    *,
    history: pd.DataFrame | None = None,
    symbol: str = "",
    timeframe: str = "D",
    display_left=None,
) -> list[list[WaveCount]]:
    degree = degree_for_timeframe(timeframe)
    cache: dict = {}
    return [
        prior_chain(
            count,
            found,
            history=history,
            symbol=symbol,
            timeframe=timeframe,
            degree=degree,
            display_left=display_left,
            search_cache=cache,
        )
        for count in counts
    ]


def _ru_day(value) -> str:
    text = str(value or "")[:10]
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return f"{text[8:10]}.{text[5:7]}.{text[0:4]}"
    return text


def prior_note(chain: list[WaveCount], *, display_left=None) -> str:
    if not chain:
        return ""
    parts = []
    shown = chain[:4]
    for item in shown:
        start = _ru_day(item.points[0].get("timestamp"))
        end = _ru_day(item.points[-1].get("timestamp"))
        parts.append(f"{pattern_ru(item.pattern)}, {direction_ru(item.direction)}, {start}–{end}")
    text = "Перед текущим счётом: " + "; ".join(parts)
    if len(chain) > len(shown):
        earliest = _ru_day(chain[-1].points[0].get("timestamp"))
        text += f"; раньше ещё {len(chain) - len(shown)}, начиная с {earliest}"
    text += "."
    text += " Связь построена по общей точке; внутреннее строение предыдущих моделей может оставаться непроверенным."
    if display_left is not None and not _starts_before(chain[-1], display_left):
        text += " Дальше влево цепочка не показана; это не доказывает отсутствия модели."
    return text


def higher_note(count: WaveCount | None, timeframe: str) -> str:
    code = higher_timeframe_code(timeframe)
    if code is None:
        return ""
    label = {"W": "неделя", "M": "месяц", "D": "день"}.get(code, code)
    if count is None or count.status == "unlabeled" or not count.points:
        return f"Старший интервал, {label}: подходящая модель пока не найдена."
    from analysis.chart_review import degree_ru

    return (
        f"Старший интервал, {label}: {pattern_ru(count.pattern)}, {direction_ru(count.direction)}, "
        f"волна {count.current_wave}, {degree_ru(count.degree)} степень."
    )
