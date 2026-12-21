"""Сводка исторических исходов для экрана. Score в вероятность не переводится."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from typing import Iterable, Optional

RESULTS = ("target_first", "invalidated", "ambiguous", "expired")
WILSON_Z = 1.96
MAX_INTERVAL_WIDTH = 0.20


@dataclass(frozen=True)
class Group:
    symbol: str
    experiment: str
    rules: str
    policy: str
    timeframe: str
    role: str
    pattern: str
    wave: str
    direction: str
    target_band: str
    cancel_band: str
    boundary: str
    horizon: int = 20

    def __post_init__(self) -> None:
        if self.horizon != 20 or self.timeframe != "D":
            raise ValueError("Эта версия рассчитана на 20 дневных свечей.")
        if self.direction not in ("up", "down") or self.boundary not in ("strict", "touch"):
            raise ValueError("Проверьте направление и условие отмены.")
        if any(not isinstance(value, str) or not value.strip() for key, value in vars(self).items() if key != "horizon"):
            raise ValueError("Заполните признаки группы.")


@dataclass(frozen=True)
class Episode:
    key: str
    group: Group
    issued: date
    horizon_end: Optional[date]
    known_at: Optional[date]
    outcome: str


def wilson_interval(hits: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = hits / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


def interval_width(hits: int, n: int) -> float | None:
    bounds = wilson_interval(hits, n)
    if bounds is None:
        return None
    return bounds[1] - bounds[0]


def historical_counts(rows: Iterable[Episode], group: Group, as_of: date) -> dict:
    used = {}
    cnt = Counter()
    for row in rows:
        if row.group != group or row.issued >= as_of:
            continue
        if not row.key:
            raise ValueError("Нет ключа эпизода.")
        if row.horizon_end is None or row.horizon_end > as_of or row.known_at is None or row.known_at > as_of:
            continue
        if row.outcome in ("no_target", "pending"):
            continue
        if row.outcome not in RESULTS:
            raise ValueError("Незнакомый исход.")
        if min(row.horizon_end, row.known_at) <= row.issued:
            raise ValueError("Проверьте порядок дат.")
        if row.outcome == "expired" and row.known_at < row.horizon_end:
            raise ValueError("Срок не мог истечь до 20-й свечи.")
        if row.key in used:
            if used[row.key] != row:
                raise ValueError("Для одного эпизода переданы противоречивые записи.")
            continue
        used[row.key] = row
        cnt[row.outcome] += 1
    n = len(used)
    hits, ambiguous = cnt["target_first"], cnt["ambiguous"]
    width = interval_width(hits, n)
    return dict(
        n=n,
        hits=hits,
        ambiguous=ambiguous,
        expired=cnt["expired"],
        invalidated=cnt["invalidated"],
        frequency=(hits / n if n else None),
        if_all_ambiguous_hit=((hits + ambiguous) / n if n else None),
        interval_width=width,
        knownThrough=max((max(row.known_at, row.horizon_end).isoformat() for row in used.values()), default=None),
    )


def frequency_for_screen(rows, group: Group, panel: dict, scenario: dict):
    if panel.get("demo") is not False or panel.get("symbol") != group.symbol or panel.get("horizon") != 20:
        raise ValueError("Проверьте инструмент, период и режим панели.")
    if scenario.get("direction") != group.direction or scenario.get("boundary") != group.boundary:
        raise ValueError("Группа и условия сценария различаются.")
    if scenario.get("status") != "active":
        return None
    row = historical_counts(rows, group, date.fromisoformat(panel["asOf"]))
    if not row["n"] or row["interval_width"] is None or row["interval_width"] > MAX_INTERVAL_WIDTH:
        return None
    return dict(
        symbol=group.symbol,
        horizon=20,
        demo=False,
        eventKey=scenario["key"],
        snapshot=panel["snapshot"],
        asOf=panel["asOf"],
        state="frequency",
        direction=group.direction,
        boundary=group.boundary,
        target=scenario["target"],
        cancel=scenario["cancel"],
        n=row["n"],
        hits=row["hits"],
        knownThrough=row["knownThrough"],
        reason="unverified",
    )


def validation_summary(records: Iterable[tuple], bands: int = 5):
    if not isinstance(bands, int) or bands < 1:
        raise ValueError("Нужно хотя бы одно деление.")
    predictions = {}
    sums = [[0, 0.0, 0] for _ in range(bands)]
    loss = reference = 0.0
    for key, probability, base, outcome in records:
        if not key or key in predictions:
            raise ValueError("Ожидается один прогноз на ключ.")
        if outcome not in RESULTS:
            raise ValueError("Используйте только эпизоды с полным сроком наблюдения и целью.")
        if any(type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 1 for value in (probability, base)):
            raise ValueError("Вероятности должны лежать от 0 до 1.")
        predictions[key] = 1
        happened = int(outcome == "target_first")
        loss += (probability - happened) ** 2
        reference += (base - happened) ** 2
        cell = sums[min(bands - 1, int(probability * bands))]
        cell[0] += 1
        cell[1] += probability
        cell[2] += happened
    n = len(predictions)
    if not n:
        return dict(n=0, brier=None, base_brier=None, calibration=[], calibration_mae=None)
    calibration = [
        dict(band=index, n=count, mean_prediction=total / count, observed=success / count)
        for index, (count, total, success) in enumerate(sums)
        if count
    ]
    mae = sum(abs(item["mean_prediction"] - item["observed"]) * item["n"] for item in calibration) / n
    return dict(n=n, brier=loss / n, base_brier=reference / n, calibration=calibration, calibration_mae=mae)


def compare_decisions(first, second):
    left, right = set(first), set(second)
    shared = left & right
    return dict(
        common_dates=len(shared),
        left_only=sorted(left - right),
        right_only=sorted(right - left),
        changed_models=sorted(key for key in shared if first[key][0] != second[key][0]),
        changed_events=sorted(key for key in shared if first[key][1] != second[key][1]),
    )


def score_is_not_probability(score: float | None, coverage: float | None) -> None:
    """Защита контракта: эти величины нельзя выдавать как вероятность."""
    if score is not None and not 0 <= float(score) <= 1:
        return
    if coverage is not None and not 0 <= float(coverage) <= 1:
        return
