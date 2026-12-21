"""Согласование младшей модели с родительской ролью старшего таймфрейма."""
from __future__ import annotations

import pandas as pd

from analysis.models import WaveCount

_MOTIVE = {"impulse", "leading_diagonal", "ending_diagonal"}
_CORRECTIVE = {"zigzag", "double_zigzag", "expanded_flat", "running_flat", "regular_flat", "triangle"}
_CORRECTIVE_WAVES = {"2", "4", "B", "X"}
_MOTIVE_WAVES = {"1", "3", "5", "A", "C", "Y"}


def closed_htf_prefix(htf: pd.DataFrame, asof) -> pd.DataFrame:
    """Оставляет только свечи старшего ТФ, уже закрытые к моменту asof."""
    if htf is None or len(htf) == 0:
        return htf
    frame = htf.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "datetime" in frame.columns:
            frame = frame.set_index("datetime")
        else:
            return frame.iloc[0:0]
    stamp = pd.Timestamp(asof)
    # Индекс старшей свечи — момент её закрытия. Более поздние бары на asof ещё не существуют.
    return frame.loc[frame.index <= stamp]


def weekly_from_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Недельные свечи из дневных. Незакрытая последняя неделя отбрасывается."""
    frame = daily.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    weekly = frame.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    # Метка W-FRI — календарная пятница. Пока последний дневной бар раньше неё, неделя не закрыта.
    # Праздничная неделя поэтому становится доступна не раньше пятницы, даже если торги закончились в четверг.
    if len(weekly) and len(frame) and frame.index[-1] < weekly.index[-1]:
        weekly = weekly.iloc[:-1]
    return weekly


def expected_slot_direction(htf: WaveCount) -> str | None:
    """Направление, которое родительская волна требует от младшей структуры."""
    wave = str(htf.current_wave)
    if wave in _CORRECTIVE_WAVES:
        return "DOWN" if htf.direction == "UP" else "UP"
    if wave in _MOTIVE_WAVES or wave in {"1", "3", "5"}:
        return htf.direction
    return None


def _stamp(raw) -> pd.Timestamp | None:
    if raw is None or raw == "":
        return None
    try:
        stamp = pd.Timestamp(raw)
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp):
        return None
    return stamp


def _slot_bounds(htf: WaveCount) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Начало текущего родительского слота и его конец, если волна уже завершена."""
    wave = str(htf.current_wave)
    start_at = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "A": 0, "B": 1, "C": 2, "W": 0, "X": 1, "Y": 2}
    if wave not in start_at or len(htf.points) <= start_at[wave]:
        return None, None
    start = _stamp(htf.points[start_at[wave]].get("timestamp"))
    end = None
    if htf.current_wave_status == "complete" and htf.points:
        end = _stamp(htf.points[-1].get("timestamp"))
    return start, end


def nested_in_parent(ltf: WaveCount, htf: WaveCount) -> bool | None:
    """True — младшая структура начинается внутри родительского слота. None — времени не хватает."""
    if not ltf.points or not htf.points:
        return None
    start, end = _slot_bounds(htf)
    child_start = _stamp(ltf.points[0].get("timestamp"))
    child_end = _stamp(ltf.points[-1].get("timestamp"))
    if start is None or child_start is None:
        return None
    if child_start < start:
        return False
    if end is not None and child_end is not None and child_end > end:
        return False
    return True


def htf_alignment(ltf: WaveCount, htf: WaveCount | None) -> float | None:
    """
    1.0 — роль, направление слота и временная вложенность допустимы.
    0.0 — место или время родительской волны нарушены.
    None — старший контекст недоступен.
    Совпадение направлений само по себе не требуется.
    """
    if htf is None or htf.status in {"unlabeled", "invalid"}:
        return None
    nested = nested_in_parent(ltf, htf)
    if nested is None:
        return None
    if nested is False:
        return 0.0
    slot_dir = expected_slot_direction(htf)
    if slot_dir is None:
        return None
    wave = str(htf.current_wave)
    if wave in _CORRECTIVE_WAVES:
        if ltf.pattern == "triangle" and wave == "2":
            return 0.0
        if ltf.pattern in _CORRECTIVE:
            return 1.0 if ltf.direction == slot_dir else 0.0
        if ltf.pattern in _MOTIVE:
            # Движущая волна внутри коррекции допустима, если идёт в сторону этой коррекции.
            return 1.0 if ltf.direction == slot_dir else 0.0
        return None
    if wave in _MOTIVE_WAVES:
        if ltf.pattern in _MOTIVE:
            return 1.0 if ltf.direction == slot_dir else 0.0
        if ltf.pattern in _CORRECTIVE:
            return 0.0
        return None
    return None
