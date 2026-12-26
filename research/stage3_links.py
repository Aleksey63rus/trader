"""Проверка стыков дневного счёта на зафиксированных срезах этапа 3."""
from collections import defaultdict
from copy import deepcopy

import pandas as pd

from analysis.chart_history import degree_for_timeframe
from analysis.count_engine import _refresh_structure
from analysis.indicators import calc_atr
from analysis.swing_detector import find_swings
from analysis.te_checklist import apply_checklist
from analysis.wave_chain import _best_connecting, _key, prior_chain
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK


def date_of(point):
    return str(pd.Timestamp(point["timestamp"]).date())


def confirm(point, prefix):
    i = int(point["idx"])
    j = point.get("confirmed_idx")
    if j is None or not 0 <= i <= j < len(prefix) or j != i + LOOKBACK:
        raise ValueError("Нет подтверждения на доступных дневных свечах")
    if pd.Timestamp(point["timestamp"]) != prefix.index[i]:
        raise ValueError("Дата не совпадает со свечой")
    field = {"HIGH": "high", "LOW": "low"}[point["kind"]]
    if abs(float(point["price"]) - float(prefix[field].iloc[i])) > 1e-9:
        raise ValueError("Цена не совпадает со свечой")
    return str(prefix.index[j].date())


def geometry(prefix):
    frame = prefix.reset_index(names="datetime")
    atr = float(calc_atr(frame, ATR_PERIOD).iloc[-1])

    def swings(lookback):
        return find_swings(frame, lookback=lookback, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    return swings(LOOKBACK), (swings(FINE_LOOKBACK), frame, atr)


def inspect_copy(count, structure):
    checked = deepcopy(count)
    _refresh_structure(checked, *structure)
    apply_checklist(checked)
    return checked


def within_pool(count, found):
    # Условия выбора те же, что в prior_chain. Индекс избегает обхода всего
    # пула на каждом звене. При равенстве оценок сохраняется исходный порядок.
    buckets = defaultdict(list)
    for item in found:
        if item.points:
            buckets[int(item.points[-1]["idx"])].append(item)
    chain, seen = [], set()
    junction = count.points[0]
    while len(chain) < 16:
        end = int(junction["idx"])
        link = _best_connecting(buckets[end], end, seen, junction)
        if link is None:
            return chain, "no_match", len(buckets[end])
        chain.append(link)
        seen.add(_key(link))
        junction = link.points[0]
    return chain, "limit", None


def prove_join(previous, following, prefix):
    a = previous.points[-1]
    b = following.points[0]
    for item in (previous, following):
        for point in item.points:
            confirm(point, prefix)
        indices = [p["idx"] for p in item.points]
        if any(i >= j for i, j in zip(indices, indices[1:])):
            raise ValueError("Нарушен порядок точек")
    if a["idx"] != b["idx"] or a["kind"] != b["kind"] or abs(a["price"] - b["price"]) > 1e-9:
        raise ValueError("Разрыв стыка")


def trace(count, found, prefix, symbol):
    chain, stop, candidates = within_pool(count, found)
    edge = chain[-1] if chain else count
    extra = []
    if stop == "no_match" and edge.points[0]["idx"] > 0:
        # Отдельное воспроизведение из префикса. Не подмешиваем готовые модели.
        extra = prior_chain(edge, [], history=prefix, available_through=prefix.index[-1],
                            symbol=symbol, degree=degree_for_timeframe("D"), extra_limit=1)
        stop = "one_extra" if extra else "no_earlier_match"
    following = count
    for previous in chain + extra:
        prove_join(previous, following, prefix)
        following = previous
    if following.points[0]["idx"] == 0:
        stop = "start"
    return {"pool_edge": date_of(edge.points[0]), "edge": date_of(following.points[0]),
            "pool_matches_before_filter": candidates, "stop": stop, "in_pool": len(chain),
            "links": [c.to_dict() for c in chain + extra]}
