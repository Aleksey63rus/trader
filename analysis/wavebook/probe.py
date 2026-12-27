"""Проверка целого звена по младшим экстремумам на том же закрытом срезе."""
from __future__ import annotations

from analysis.corrections_te import _corrective_leg, _motive_leg, _triangle_leg, _zigzag_leg
from analysis.diagonal_te import _leg_form
from analysis.impulse_te import _child_impulse
from analysis.swing_detector import find_swings
from config import ATR_PERIOD, ATR_MULTIPLIER, FINE_LOOKBACK, LOOKBACK

from .logic import FRAMES, closes, same_turn, starts


def check_leg(parent, wave, points, frame):
    """Диагностика формы на одном уровне. Не меняет чек-лист основной модели."""
    if len(points) not in (4, 6) or any(a.idx >= b.idx for a, b in zip(points, points[1:])):
        return "UNKNOWN"
    pattern = parent["pattern"]
    if pattern in ("leading_diagonal", "ending_diagonal"):
        shape = _leg_form(points, allow_impulse=pattern == "leading_diagonal" and wave in "135")
        return "PASS" if shape in {"3", "5"} else shape
    if pattern == "triangle":
        return _triangle_leg(points, allow_nested_triangle=wave in ("D", "E"))
    if pattern == "double_zigzag" and wave in ("W", "Y"):
        return _zigzag_leg(points)
    if wave == "3":
        return _child_impulse(points, frame, "UP" if points[0].kind == "LOW" else "DOWN")
    if wave in ("1", "5", "C") or (wave == "A" and pattern == "zigzag"):
        return _motive_leg(points, frame, "A" if wave in ("1", "A") else "C")
    return _corrective_leg(points)


def inspect_leg(parent, wave, a, b, indexed):
    """Сверяем цены на обеих границах, без привязки к одной метке разных свечей."""
    pivots, frame = indexed
    hits = [[i for i, (_, turn) in enumerate(pivots) if same_turn(anchor, turn)] for anchor in (a, b)]
    if any(len(q) != 1 for q in hits) or hits[0][0] >= hits[1][0]:
        return {"status": "UNKNOWN", "reason": "anchors", "size": 0}
    inside = [x for x, _ in pivots[hits[0][0]:hits[1][0]+1]]
    result = check_leg(parent, wave, inside, frame)
    return {"status": result, "size": len(inside), "reason": "shape",
            "points": [[str(x.timestamp), x.price] for x in inside] if len(inside) in (4, 6) else []}


def pivots(frame, tf, lookback):
    turns = find_swings(frame, lookback=lookback, atr_period=ATR_PERIOD, atr_multiplier=ATR_MULTIPLIER)
    result = []
    for p in turns:
        if p.confirmed_idx is None or p.confirmed_idx >= len(frame):
            continue
        t = frame.index[p.idx]
        end = frame.period_end.iloc[p.idx] if "period_end" in frame else closes(frame, p.idx, tf)
        result.append((p, {"kind": p.kind, "price": p.price, "start": str(starts(t, tf)), "end": str(end)}))
    return result, frame.reset_index(names="datetime")


def inspect_structure(relations, layers, frames):
    indexed = {}
    for edge in relations:
        if not edge["legs"]:
            continue
        parent = layers[edge["upper"]]["models"][0]
        for i, leg in enumerate(edge["legs"]):
            a, b = parent["points"][i:i+2]
            leg["probes"] = []
            for tf in FRAMES[FRAMES.index(edge["lower"]):]:
                if frames[tf] is None or layers[tf]["bad"] or layers[edge["upper"]]["bad"]:
                    leg["probes"].append({"tf": tf, "status": "UNKNOWN", "size": 0, "reason": "quality"})
                    if layers[edge["upper"]]["bad"]:
                        break
                    continue
                for window in dict.fromkeys((LOOKBACK, FINE_LOOKBACK)):
                    if (tf, window) not in indexed:
                        indexed[tf, window] = pivots(frames[tf], tf, window)
                    probe = inspect_leg(parent, leg["wave"], a, b, indexed[tf, window])
                    leg["probes"].append({"tf": tf, "window": window, **probe})
                # Переход ниже только при отсутствии однозначной формы на соседнем уровне.
                if any(p["status"] != "UNKNOWN" for p in leg["probes"]):
                    break
