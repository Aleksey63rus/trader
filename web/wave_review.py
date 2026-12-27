"""Проверка связности истории и объяснение выбора на рабочем графике."""
from __future__ import annotations

import math
from copy import deepcopy

import pandas as pd

from analysis.count_engine import _refresh_structure
from analysis.indicators import calc_atr
from analysis.labels_ru import direction_ru, pattern_ru
from analysis.models import WaveCount
from analysis.recent_wave import _valid_points
from analysis.search_trace import rank_id
from analysis.swing_detector import find_swings
from analysis.te_checklist import apply_checklist
from analysis.wave_chain import _complete, prior_chains as original_chains, prior_note
from config import ATR_MULTIPLIER, ATR_PERIOD, FINE_LOOKBACK, LOOKBACK


class ReviewedChain(list[WaveCount]):
    """В график попадает только непрерывная часть до первого нарушения."""

    def __init__(self):
        super().__init__()
        self.stop = ""


def _in_slice(model: WaveCount, history: pd.DataFrame) -> bool:
    if not model.points or not _valid_points(model, history):
        return False
    for point in model.points:
        field = {"HIGH": "high", "LOW": "low"}.get(point.get("kind"))
        if field not in history or point["confirmed_idx"] != point["idx"] + LOOKBACK:
            return False
        try:
            price = float(point["price"])
            actual = float(history[field].iloc[point["idx"]])
        except (TypeError, KeyError, ValueError):
            return False
        if not math.isfinite(price) or not math.isclose(price, actual, abs_tol=1e-9, rel_tol=0):
            return False
    return True


def _failure(model: WaveCount) -> str:
    for rule in model.rule_results:
        if rule["result"] == "FAIL":
            key = rule["rule"]
            name = {"a_internal": "нарушено строение волны A", "c_internal": "нарушено строение волны C",
                    "b_internal": "нарушено строение волны B", "triangle_internal": "нарушено строение треугольника"}
            return name.get(key, f"нарушено правило {key}")
    for item in model.checklist_items:
        if item.get("result") == "FAIL":
            return f"нарушен пункт «{item['label']}»"
    if model.status == "invalid" or not _complete(model):
        return "повторная проверка не подтвердила завершённую форму"
    return ""


def _join_error(previous, following, history):
    if previous.symbol != following.symbol or previous.timeframe != following.timeframe:
        return "инструмент или интервал не совпадает с текущим счётом"
    if not _in_slice(previous, history):
        return "дата, цена или подтверждение точки не совпадают с доступными свечами"
    end, start = previous.points[-1], following.points[0]
    if (end["idx"] != start["idx"] or end["kind"] != start["kind"]
            or abs(float(end["price"]) - float(start["price"])) > 1e-9):
        return "точки смежных моделей не совпадают"
    return ""


def review_links(counts, chains, history):
    """Перепроверка выбранных звеньев на том же срезе. Подмены другим счётом нет."""
    output = [ReviewedChain() for _ in counts]
    if not any(chains):
        return output
    frame = history.reset_index(names="datetime")
    atrs = calc_atr(frame, ATR_PERIOD)
    atr = float(atrs.iloc[-1]) if len(atrs) and pd.notna(atrs.iloc[-1]) else None
    fine = find_swings(frame, lookback=FINE_LOOKBACK, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    checked = {}
    for current, chain, kept in zip(counts, chains, output, strict=True):
        if not chain:
            continue
        if not _in_slice(current, history):
            kept.stop = "Подтверждение точек текущего счёта не удалось сверить. Предыдущая цепочка скрыта."
            continue
        following = current
        for previous in chain:
            error = _join_error(previous, following, history)
            if not error:
                if id(previous) not in checked:
                    copy = deepcopy(previous)
                    _refresh_structure(copy, fine, frame, atr)
                    apply_checklist(copy)
                    checked[id(previous)] = (copy, _failure(copy))
                link, error = checked[id(previous)]
            if error:
                stamp = history.index[following.points[0]["idx"]]
                fmt = "%d.%m.%Y %H:%M" if current.timeframe.endswith("H") else "%d.%m.%Y"
                kept.stop = (f"Разрыв на стыке {stamp.strftime(fmt)}. В предыдущей модели "
                             f"«{pattern_ru(previous.pattern)}» {error}. "
                             "Это звено и более раннее продолжение скрыты.")
                break
            kept.append(link)
            following = link
    return output


def reviewed_chains(counts, found, *, history, symbol, timeframe, display_left):
    raw = original_chains(counts, found, history=history, symbol=symbol,
                          timeframe=timeframe, display_left=display_left)
    return review_links(counts, raw, history)


def history_note(chain, display_left=None):
    note = prior_note(chain, display_left=display_left)
    stop = getattr(chain, "stop", "")
    return " ".join(part for part in (note, stop) if part)


def history_notes(chains, higher_prior, display_left):
    previous = history_note(chains[0], display_left) if chains else ""
    higher = history_note(higher_prior, display_left) if higher_prior is not None else ""
    return {
        "previous_waves": previous or (
            "В найденном наборе предыдущая завершённая модель не найдена. "
            "Более ранний поиск отдельно не выполнялся."
        ),
        "higher_previous": higher.replace("Перед текущим счётом", "Перед счётом старшего интервала", 1),
    }


def _harmony_shift(report, counts):
    """Называем причину только по сохранённым шагам именно этой тройки."""
    steps = (report or {}).get("rank_final_steps") or []
    ids = [rank_id(c) for c in counts]
    if len(ids) < 2 or not steps or steps[-1].get("order") != ids or len(set(ids)) != len(ids):
        return None
    for before, after in zip(steps, steps[1:]):
        if before.get("stage") != "чек-лист" or after.get("stage") != "гармония":
            continue
        earlier = before.get("order") or []
        if (after.get("order") == ids and len(earlier) == len(ids)
                and set(earlier) == set(ids) and earlier[0] != ids[0]):
            return ids.index(earlier[0])
    return None


def daily_comparison(counts, history, report):
    """Остаток считается по полному префиксу, включая торговые выходные."""
    if (not counts or counts[0].role != "primary" or any(
            c.symbol != counts[0].symbol or c.timeframe != "D" or c.status not in {"complete", "developing"}
            or c.checklist_verdict == "fail" or not _in_slice(c, history) for c in counts)):
        return None
    rows = []
    for slot, count in enumerate(counts):
        end = count.points[-1]
        rows.append({
            "slot": slot, "label": f"{pattern_ru(count.pattern)} · {direction_ru(count.direction)}",
            "start": str(history.index[count.points[0]["idx"]].date()),
            "end": str(history.index[end["idx"]].date()),
            "confirmed": str(history.index[end["confirmed_idx"]].date()),
            "tail": len(history) - 1 - end["idx"],
            "checklist": count.checklist_verdict, "structure": count.structure_confirmed,
        })
    newest = min(rows, key=lambda row: row["tail"])
    return {"rows": rows, "fresher_slot": newest["slot"] or None,
            "before_harmony": _harmony_shift(report, counts)}
