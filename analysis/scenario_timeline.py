"""История целей на проверенных снимках E. Никаких весов торговых решений."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import pandas as pd
import numpy as np

from analysis.forecast_eval import evaluate_forecast, usable_levels
from analysis.history import HORIZON_BARS as H, ROOT, WARMUP_BARS, snapshot_id
from analysis.indicators import calc_atr
from analysis.probability import boundary_of
from config import ARCHIVED_E_RULES_VERSION, ATR_PERIOD
from core.data_loader import load_csv

POLICY = "level-20-v1"
LIVE_POLICY = "level-until-event-v1"
SYMBOLS = ("SBER", "IMOEX")
RESOLVED = {"target_first", "invalidated", "ambiguous", "expired"}
REPORTS = ROOT / "research/stage_e1"


def choose_level(frame: pd.DataFrame, row: dict) -> tuple[str, float | None]:
    """Только доступные на закрытии уровни. Прошлое касание исключает именно этот уровень."""
    if row["status"] == "complete" or row["current_wave_status"] == "complete":
        return "completed_structure", None
    if row["status"] != "developing" or not row["points"]:
        return "diagnostic", None
    i = row["formed_idx"]
    close = float(frame.close.iloc[i])
    levels = usable_levels(row["targets"], row["direction"], close)
    prices = [float(t["price"]) for t in levels if isfinite(t["price"]) and t["price"] > 0]
    if not prices:
        return "no_target", None
    up = row["direction"] == "UP"
    start = min(p["idx"] for p in row["points"])
    window = frame.iloc[start:i+1]
    extreme = window.high.max() if up else window.low.min()
    target = min((p for p in prices if (p > extreme if up else p < extreme)),
                 key=lambda p: abs(p-close), default=None)
    if target is None:
        return "already_reached", None
    if row["pattern"] not in {"impulse", "leading_diagonal", "ending_diagonal"}:
        return "complex_rules", target
    cancel = row["invalidation_price"]
    if not cancel or not isfinite(cancel) or cancel <= 0 or (cancel >= close if up else cancel <= close):
        return "missing_level", target
    return "active", target


def band(distance, atr):
    return 0 if distance < 2*atr else 1 if distance < 5*atr else 2


@dataclass(frozen=True)
class Issue:
    key: str
    index: int
    target: float | None
    outcome: str
    event_index: int | None
    group: tuple | None
    role: str
    boundary: str
    invalidation: float | None = None


def _event_without_deadline(opens, high, low, index, direction, target, cancel, boundary):
    """Первое событие на доступном префиксе; отсутствие события не завершает сценарий."""
    highs, lows = high[index + 1 :], low[index + 1 :]
    if direction == "UP":
        hit = highs >= target
        invalid = lows <= cancel if boundary == "touch" else lows < cancel
    else:
        hit = lows <= target
        invalid = highs >= cancel if boundary == "touch" else highs > cancel
    indices = np.flatnonzero(hit | invalid)
    if not len(indices):
        return "pending", None
    offset = int(indices[0])
    event_index = index + 1 + offset
    if hit[offset] and invalid[offset]:
        opened = opens[event_index]
        target_at_open = opened >= target if direction == "UP" else opened <= target
        if direction == "UP":
            cancel_at_open = opened <= cancel if boundary == "touch" else opened < cancel
        else:
            cancel_at_open = opened >= cancel if boundary == "touch" else opened > cancel
        outcome = "target_first" if target_at_open else "invalidated" if cancel_at_open else "ambiguous"
    else:
        outcome = "target_first" if hit[offset] else "invalidated"
    return outcome, event_index


def timeline(frame: pd.DataFrame, rows: list[dict], *, policy: str = POLICY) -> tuple[list[Issue], dict[str, Issue]]:
    """Вход — журнал выпусков одного инструмента в порядке выдачи, свечи по дату просмотра.

    Столбцы старых исходов не читаются. Пересекающиеся разметки с общей
    парой уровней продолжают один выпуск, в том числе при смене роли.
    """
    if policy not in {POLICY, LIVE_POLICY}:
        raise ValueError("Неизвестная политика сценариев.")
    atr = calc_atr(frame, ATR_PERIOD) if policy == POLICY else None
    opens = frame["open"].to_numpy()
    high = frame["high"].to_numpy()
    low = frame["low"].to_numpy()
    issued, by_id = [], {}
    by_levels, by_structure = {}, {}
    for row in sorted(rows, key=lambda r: (r["formed_idx"], r["role"] != "primary")):
        i = row["formed_idx"]
        if i >= len(frame) or row["kind"] == "unlabeled":
            continue
        if (i < 0 or row["close"] != frame.close.iloc[i] or str(frame.index[i]) != row["formed_at"]
                or any(not 0 <= p["idx"] <= (p.get("confirmed_idx") or p["idx"]) <= i for p in row["points"])):
            raise ValueError("Сценарий не соответствует доступным свечам.")
        end = min(i + row["observations"] - 1, len(frame)-1)
        structure = json.dumps(row["identity"])
        boundary = boundary_of(row["pattern"], row["current_wave"])
        cancel, direction = row["invalidation_price"], row["direction"]
        state, target = choose_level(frame, row)
        prev_end, previous = by_structure.get(structure, (-2, None))
        if prev_end >= i-1:
            target = previous.target
        conditions = (direction, target, cancel, boundary, H if policy == POLICY else None)
        level_end, old_issue = by_levels.get(conditions, (-2, None))
        if prev_end >= i-1:
            issue = previous
        elif state == "active" and level_end >= i-1:
            issue = old_issue
        else:
            group, event_index = None, None
            key = (row["data_snapshot_id"], policy, row["episode_id"], row["role"], conditions)
            if state == "active":
                # Проверка всего начального отрезка уже выполнена в choose_level.
                if policy == POLICY:
                    result = evaluate_forecast(frame, i, direction=direction,
                        target={"kind":"level", "price":target}, invalidation=cancel,
                        current_wave=row["current_wave"], pattern=row["pattern"], start_idx=i, horizon=H)
                    state, event_index = result["outcome"], result["event_idx"]
                    scale = atr.iloc[i]
                else:
                    state, event_index = _event_without_deadline(opens, high, low, i, direction, target, cancel, boundary)
                    scale = None
                if scale is not None and isfinite(scale) and scale > 0:
                    group = (row["symbol"], row["data_snapshot_id"], row["rules_version"], POLICY,
                             row["experiment"], row["timeframe"], row["role"], row["pattern"],
                             row["current_wave"], row["current_wave_status"], direction, boundary, H,
                             band(abs(target-row["close"]), scale), band(abs(cancel-row["close"]), scale))
            issue = Issue(hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24],
                          i, target, state, event_index, group, row["role"], boundary, cancel)
            issued.append(issue)
        by_id[row["episode_id"]] = issue
        by_structure[structure] = max(prev_end, end), issue
        if issue.outcome in RESOLVED or issue.outcome == "pending":
            by_levels[conditions] = max(level_end, end), issue
    return issued, by_id


def history_at(issues: list[Issue], forecast: Issue, *, baseline=False) -> dict:
    """Только полные непересекающиеся окна. При выпуске t доступны исходы по t включительно."""
    counts = Counter()
    first, last = None, None
    for item in issues:
        if item.index + H > forecast.index:
            break
        if not item.group or not forecast.group or item.outcome not in RESOLVED:
            continue
        if (item.group[:6] != forecast.group[:6] if baseline else item.group != forecast.group):
            continue
        if last is not None and item.index < last:
            continue
        first = item.index if first is None else first
        last = item.index + H
        counts[item.outcome] += 1
    return dict(n=sum(counts.values()), hits=counts["target_first"], ambiguous=counts["ambiguous"],
                expired=counts["expired"], invalidated=counts["invalidated"], first=first, through=last)


def _read_checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Изменился файл {path.name}. Нужна повторная проверка архива.")
    return raw


def archive(symbol):
    """Кэш меняется при замене исходного файла. Полные базы и учебные ряды сюда не попадают."""
    if symbol not in SYMBOLS:
        raise KeyError(symbol)
    files = (ROOT/f"data/research/{symbol}_ISS_D.csv", ROOT/f"research/stage_e/{symbol}_episodes.json",
             REPORTS/"rankings.csv", REPORTS/"inputs.json", REPORTS/"checks.json")
    return _archive(symbol, files, tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in files), ARCHIVED_E_RULES_VERSION)


@lru_cache(maxsize=2)
def _archive(symbol, files, revisions, rules):
    path, episodes, rankings, inputs, checks = files
    hashes = json.loads(inputs.read_bytes())["sha256"]
    _read_checked(path, hashes[path.relative_to(ROOT).as_posix()])
    snapshot = snapshot_id(path, rules_version=rules)
    frame = load_csv(path)
    rows = json.loads(_read_checked(episodes, hashes[episodes.relative_to(ROOT).as_posix()]))["E5"]
    if not rows or any(r["data_snapshot_id"] != snapshot or r["rules_version"] != rules
                       or r["symbol"] != symbol or r["experiment"] != "E5"
                       or r["timeframe"] != "D" or r["horizon_bars"] != H for r in rows):
        raise ValueError("Журнал и версия расчёта не совпадают.")
    raw = _read_checked(rankings, json.loads(checks.read_bytes())[symbol]["rankings_sha256"])
    days = [d for d in csv.DictReader(raw.decode().splitlines()) if d["symbol"] == symbol]
    if [d["date"] for d in days] != [str(t.date()) for t in frame.index[WARMUP_BARS:]]:
        raise ValueError("Даты журнала и свечей не совпадают.")
    return frame, rows, days, snapshot


def day_panel(frame, rows, day, snapshot):
    """Факты по дату просмотра. Замороженные баллы относятся к первому показу каждой разметки."""
    i = int(day["idx"])
    frame = frame.iloc[:i+1]
    if day["date"] != str(frame.index[-1].date()):
        raise ValueError("Дата прогноза не совпадает с графиком.")
    _issued, by_id = timeline(frame, rows, policy=LIVE_POLICY)
    lookup = {r["episode_id"]:r for r in rows if r["formed_idx"] <= i}
    symbol = day["symbol"]
    scenarios = {}
    def stamp(index):
        return str(frame.index[index].date()) if index is not None else None

    for rank, (key, weekly) in enumerate(zip(day["E5"].split(), day["E5_weekly"].split(), strict=True)):
        r, issue = lookup[key], by_id[key]
        if not (r["formed_idx"] <= i < r["formed_idx"] + r["observations"] and
                r["data_snapshot_id"] == snapshot and r["symbol"] == symbol):
            raise ValueError("Разметка относится к другому снимку или дате.")
        if issue.key in scenarios:
            scenarios[issue.key]["variants"] += 1
            continue
        status = "active" if issue.outcome == "pending" else issue.outcome
        eligible = issue.outcome in RESOLVED or status == "active"
        # Частоты level-20-v1 не относятся к событию без срока и не показываются.
        end = issue.event_index
        scenarios[issue.key] = dict(
            key=issue.key, variants=1, rank=rank+1, role="primary" if not rank else "alternate",
            direction=r["direction"].lower(), status=status, target=issue.target,
            cancel=issue.invalidation if eligible else None, boundary=issue.boundary,
            issued=stamp(issue.index), initialRole=issue.role, initialClose=float(frame.close.iloc[issue.index]),
            elapsed=(end if end is not None else i)-issue.index if eligible else None,
            ended=stamp(end), historical=None, estimate=None,
            pattern=r["pattern"], wave=r["current_wave"], weekly=weekly,
            score=r["score"], coverage=r["score_coverage"], scoredAt=stamp(r["formed_idx"]),
            points=[[stamp(p["idx"]),p["price"]] for p in r["points"]])
    return dict(symbol=symbol, asOf=stamp(i), close=float(frame.close.iloc[i]), snapshot=snapshot,
                experiment="E5", policy=LIVE_POLICY, unit="RUB" if symbol=="SBER" else "POINT", decimals=2,
                horizon=None, demo=False, weeklyBars=int(day["weeks"]), weeklyConfirmed=bool(int(day["confirmed"])),
                scenarios=list(scenarios.values()))
