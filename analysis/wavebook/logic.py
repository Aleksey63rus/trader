"""Сопоставление опор, сценариев и выпусков на доступных к срезу свечах."""
from __future__ import annotations

import hashlib
import json
from math import isfinite

import pandas as pd

from analysis.labels_ru import pattern_ru, direction_ru
from analysis.market_periods import period_close_at
from analysis.probability import boundary_of
from analysis.research_e import freeze_hypothesis
from analysis.scenario_timeline import choose_level, _event_without_deadline
from analysis.wave_chain import BLOCKED

FRAMES = ("M", "W", "D", "8H", "4H", "2H", "1H")
POLICY = "guide7-review-1"
MOTIVE = {"impulse", "leading_diagonal", "ending_diagonal"}
CORRECTIONS = {"zigzag", "double_zigzag", "expanded_flat", "regular_flat", "running_flat", "triangle"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def closes(frame, i, tf):
    confirmed = frame.confirmed_at.iloc[i] if "confirmed_at" in frame else None
    return period_close_at(frame.index[i], tf, confirmed_at=confirmed)


def starts(stamp, tf):
    t = pd.Timestamp(stamp)
    if tf == "W":
        return t.normalize() - pd.Timedelta(days=t.day_of_week)
    if tf == "M":
        return t.normalize().replace(day=1)
    return t


def eligible(m):
    return (m.status in {"complete", "developing"} and m.pattern in MOTIVE | CORRECTIONS
            and m.pattern not in BLOCKED and m.direction in {"UP", "DOWN"}
            and bool(m.points) and not m.overlap_exception and m.checklist_verdict != "fail"
            and not any(e["result"] == "FAIL" for e in m.checklist_items + m.rule_results))


def proven(m):
    return (eligible(m) and m.checklist_verdict == "pass" and m.structure_confirmed
            and bool(m.checklist_items) and bool(m.rule_results)
            and all(r["result"] in {"PASS", "NOT_APPLICABLE"} for r in m.rule_results + m.checklist_items))


def identity(m):
    # Номер в очереди, статус, роль и рейтинговые баллы при этом могут меняться.
    return digest([m.symbol, m.timeframe, m.pattern, m.direction, str(m.current_wave),
                   [[p["timestamp"], p["kind"], p["price"]] for p in m.points]])


def describe(m, frame, position=None):
    tf = m.timeframe
    points = []
    for p in m.points:
        i, j = p["idx"], p["confirmed_idx"]
        points.append({"index": i, "time": str(frame.index[i]), "start": str(starts(frame.index[i], tf)),
                       "end": str(frame.period_end.iloc[i] if "period_end" in frame else closes(frame, i, tf)),
                       "price": p["price"], "kind": p["kind"],
                       "confirmedBar": str(frame.index[j]), "available": str(closes(frame, j, tf)),
                       "delayBars": int(j - i)})
    return {"id": identity(m), "name": f"{pattern_ru(m.pattern)} · {direction_ru(m.direction)}",
            "tf": tf, "pattern": m.pattern, "direction": m.direction, "degree": m.degree,
            "wave": str(m.current_wave), "complete": m.status == "complete" or m.current_wave_status == "complete",
            "verdict": m.checklist_verdict, "proven": proven(m), "position": position,
            "structure": bool(m.structure_confirmed), "score": m.score, "coverage": m.score_coverage,
            "tail": len(frame) - 1 - points[-1]["index"], "points": points,
            "questions": [e["label"] for e in m.checklist_items if e["result"] == "UNKNOWN"],
            "unknown": [e["rule"] for e in m.rule_results if e["result"] == "UNKNOWN"],
            "passed": [e["rule"] for e in m.rule_results if e["result"] == "PASS"]}


def paths(counts, frame):
    """Полный список допущенных ценовых путей. На экране показываются первые три."""
    found, excluded, by_event = [], [], {}
    close = float(frame.close.iloc[-1])
    for m in counts:
        if not eligible(m):
            continue
        row = freeze_hypothesis(m, formed_at=str(frame.index[-1]), formed_idx=len(frame)-1, close=close)
        state, target = choose_level(frame, row)
        if state != "active":
            excluded.append({"model": identity(m), "cause": state})
            continue
        cancel = m.invalidation_price
        boundary = boundary_of(m.pattern, str(m.current_wave))
        if (cancel is None or not isfinite(cancel) or not isfinite(target)
                or not m.invalidation_rule or not m.rule_results):
            excluded.append({"model": identity(m), "cause": "missing_level"})
            continue
        wave_id = identity(m)
        event = digest([m.symbol, m.timeframe, m.direction, target, cancel, boundary])
        if event in by_event:
            by_event[event]["models"].append(wave_id)
            continue
        anchor = m.points[-1]
        confirmed = str(closes(frame, anchor["confirmed_idx"], m.timeframe))
        previous = m.points[-2]["price"] if len(m.points) > 1 else None
        condition = "Подтверждение всей модели требует проверки подволн."
        if previous and str(m.current_wave) in {"3", "5"}:
            move = "выше" if m.direction == "UP" else "ниже"
            condition = f"Ориентир продолжения — выход {move} {previous:g}. " + condition
        else:
            condition = "Дождаться подтверждённого конца коррекции. " + condition
        path = {"event": event, "models": [wave_id], "direction": m.direction, "target": float(target),
                "cancel": float(cancel), "boundary": boundary, "rule": m.invalidation_rule,
                "anchor": anchor["price"], "confirmed": confirmed, "proven": proven(m),
                "condition": condition,
                "wave": str(m.current_wave), "pattern": m.pattern, "role": m.role,
                "source": m.timeframe, "formed": str(closes(frame, -1, m.timeframe)),
                "formedBar": str(frame.index[-1]), "version": m.rules_version, "policy": POLICY}
        by_event[event] = path
        found.append(path)
    return found, excluded


def outcome(frame, path):
    """Исход замороженной пары границ после выпуска, без смены цели."""
    bar = pd.Timestamp(path["formedBar"])
    if bar not in frame.index:
        return "unknown", None
    i = int(frame.index.get_loc(bar))
    state, idx = _event_without_deadline(frame.open.to_numpy(), frame.high.to_numpy(), frame.low.to_numpy(),
                                         i, path["direction"], path["target"], path["cancel"], path["boundary"])
    return state, None if idx is None else str(closes(frame, idx, path["source"]))


def slot(parent):
    """Последнее звено старшей разметки. Степень модели не определяется по свечам."""
    p = parent["points"]
    if not p or (len(p) < 2 and parent["complete"]):
        return None
    wave = parent["wave"]
    alphabet = ("12345" if parent["pattern"] in MOTIVE else "ABCDE" if parent["pattern"] == "triangle"
                else "WXY" if parent["pattern"] == "double_zigzag" else "ABC")
    if wave not in list(alphabet):
        return None
    i = alphabet.index(wave)
    if len(p) <= i or (parent["complete"] and len(p) != i + 2):
        return None
    start, end = p[i], p[i+1] if parent["complete"] else None
    direction = "UP" if start["kind"] == "LOW" else "DOWN"
    return start, end, direction


def fits_role(parent, child):
    """Для заполнения целого звена. Частичное совпадение не доказывает роль."""
    p, w, c = parent["pattern"], parent["wave"], child["pattern"]
    if p == "impulse":
        if w in ("2", "4"):
            return c in CORRECTIONS and not (w == "2" and c == "triangle")
        return c == "impulse" or (w == "1" and c == "leading_diagonal") or (w == "5" and c == "ending_diagonal")
    if p in ("ending_diagonal", "leading_diagonal"):
        if w in ("2", "4") or p == "ending_diagonal":
            return c in {"zigzag", "double_zigzag"}
        return c in {"impulse", "zigzag", "double_zigzag"}
    if p == "triangle":
        return c in {"zigzag", "double_zigzag"} or (w in {"D", "E"} and c == "triangle")
    if p == "double_zigzag":
        return c in CORRECTIONS if w == "X" else c == "zigzag"
    if w == "B":
        return c in CORRECTIONS and not (p.endswith("flat") and c == "triangle")
    if w == "A" and p.endswith("flat"):
        return c in CORRECTIONS - {"triangle"}
    if w in ("A", "C"):
        return c == "impulse" or c == ("leading_diagonal" if w == "A" else "ending_diagonal")
    return None


def same_turn(parent, child):
    return (parent["kind"] == child["kind"] and abs(parent["price"]-child["price"]) < 1e-9
            and child["start"] < parent["end"] and parent["start"] < child["end"])


def compare(parent, child):
    bounds = slot(parent)
    result = {"parent": parent["id"], "child": child["id"], "time": None, "direction": None,
              "role": None, "structure": None, "anchors": None, "result": "insufficient"}
    if bounds is None or not child["points"]:
        return result
    a, b, expected = bounds
    head, tail = child["points"][0], child["points"][-1]
    time_ok = head["end"] > a["start"] and (b is None or tail["start"] < b["end"])
    anchors = same_turn(a, head) and (b is None or same_turn(b, tail))
    direction = child["direction"] == expected
    role = fits_role(parent, child)
    structure = True if child["complete"] and child["proven"] else None
    result.update(time=time_ok, direction=direction, role=role, structure=structure, anchors=anchors)
    if not time_ok or not anchors or not direction:
        result["result"] = "degree"
    elif role is False:
        # При несовпадающих границах или недоказанном младшем счёте
        # нельзя признать старшую модель нарушившей правило.
        result["result"] = "rule" if structure and b is not None else "degree"
    elif role is True and structure:
        result["result"] = "compatible" if b is not None else "partial"
    else:
        result["result"] = "insufficient"
    return result


def legs(parent, layer):
    """Сверка завершённых звеньев, включая уже проверенные варианты вне тройки."""
    alphabet = ("12345" if parent["pattern"] in MOTIVE else "ABCDE" if parent["pattern"] == "triangle"
                else "WXY" if parent["pattern"] == "double_zigzag" else "ABC")
    result = []
    children = layer["models"] + layer["alternatives"]
    children += [link for m in layer["models"] for link in m.get("before", [])]
    for i, wave in enumerate(alphabet[:len(parent["points"])-1]):
        leg = {**parent, "wave": wave, "complete": True, "points": parent["points"][:i+2]}
        start, end = leg["points"][-2:]
        matches = {}
        for child in children:
            if (not child["complete"] or not same_turn(start, child["points"][0])
                    or not same_turn(end, child["points"][-1])):
                continue
            info = compare(leg, child)
            matches[child["id"]] = {**info, "name": child["name"]}
        result.append({"wave": wave, "start": start["time"], "end": end["time"],
                       "matches": list(matches.values())})
    return result


def ladder(layers):
    """Одна таблица связей читается в обе стороны. Нет подмены отсутствующей ступени."""
    edges = []
    for large, small in zip(FRAMES, FRAMES[1:]):
        a, b = layers[large], layers[small]
        pairs = [compare(p, c) for p in a["models"] for c in b["models"]]
        status = pairs[0]["result"] if pairs else "insufficient"
        best = next((q for q in pairs if q["result"] == "compatible"), None)
        if best and best is not pairs[0]:
            status = "alternative"
        if a["bad"] or b["bad"]:
            status = "insufficient"
        edges.append({"upper": large, "lower": small, "status": status, "pairs": pairs,
                      "legs": legs(a["models"][0], b) if a["models"] else []})
    return edges
