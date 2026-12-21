"""Контроль исходного этапа E по сохранённым эпизодам. Исходные файлы не меняет."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import WARMUP_BARS, load_history
from analysis.research_e import summarize
from research.archive_guard import require_original_rules

STAGE_E = ROOT / "research" / "stage_e"
OUT = ROOT / "research" / "stage_e1"
RESOLVED = {"target_first", "invalidated", "ambiguous", "expired"}
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")


def _day(value: str) -> str:
    return str(value)[:10]


def _identity_key(episode: dict) -> str:
    ident = episode.get("identity")
    return json.dumps(ident, ensure_ascii=False, default=str)


def _event_key(episode: dict) -> str:
    target = episode.get("primary_target") or {}
    return json.dumps(
        {
            "pattern": episode.get("pattern"),
            "direction": episode.get("direction"),
            "wave": episode.get("current_wave"),
            "target": None if target.get("price") is None else round(float(target["price"]), 4),
            "cancel": None
            if episode.get("invalidation_price") is None
            else round(float(episode["invalidation_price"]), 4),
            "kind": episode.get("kind"),
        },
        ensure_ascii=False,
    )


def _load_episodes(symbol: str) -> dict:
    return json.loads((STAGE_E / f"{symbol}_episodes.json").read_text(encoding="utf-8"))


def _calendar(symbol: str) -> list[str]:
    frame, _name, _source = load_history(symbol)
    return [_day(stamp) for stamp in frame.index[WARMUP_BARS:]]


def _expand(episodes: list[dict], calendar: list[str]) -> dict[str, list[dict]]:
    index = {day: pos for pos, day in enumerate(calendar)}
    by_date: dict[str, list[dict]] = {day: [] for day in calendar}
    mismatches = 0
    for episode in episodes:
        start = _day(episode["formed_at"])
        end = _day(episode.get("last_seen") or episode["formed_at"])
        if start not in index or end not in index:
            mismatches += 1
            continue
        left, right = index[start], index[end]
        span = right - left + 1
        if int(episode.get("observations") or 1) != span:
            mismatches += 1
        for pos in range(left, right + 1):
            by_date[calendar[pos]].append(episode)
    return by_date, mismatches


def _funnel(episodes: list[dict], observations: int) -> dict:
    kinds = Counter(item.get("kind") for item in episodes)
    outcomes = Counter(item.get("outcome") for item in episodes)
    resolved = [item for item in episodes if item.get("outcome") in RESOLVED]
    developing = [item for item in episodes if item.get("kind") in {"developing_forecast", "no_target"}]
    return {
        "observations_after_warmup": observations,
        "unlabeled_episodes": kinds.get("unlabeled", 0),
        "no_target_episodes": kinds.get("no_target", 0),
        "already_reached": outcomes.get("already_reached", 0),
        "completed_structure_episodes": kinds.get("completed_structure", 0),
        "developing_or_no_target": len(developing),
        "new_episodes": len(episodes),
        "repeats": sum(max(0, int(item.get("observations") or 1) - 1) for item in episodes),
        "resolved": len(resolved),
        "pending": outcomes.get("pending", 0),
        "target_first": outcomes.get("target_first", 0),
        "invalidated": outcomes.get("invalidated", 0),
        "expired": outcomes.get("expired", 0),
        "ambiguous": outcomes.get("ambiguous", 0),
        "target_first_rate": None if not resolved else outcomes.get("target_first", 0) / len(resolved),
        "expired_share_of_resolved": None if not resolved else outcomes.get("expired", 0) / len(resolved),
        "expired_more_often_than_target": outcomes.get("expired", 0) > outcomes.get("target_first", 0),
    }


def _role_split(episodes: list[dict]) -> dict:
    developing = [item for item in episodes if item.get("kind") in {"developing_forecast", "no_target"}]
    out = {}
    for role in ("primary", "alternate"):
        rows = [item for item in developing if item.get("role") == role]
        resolved = [item for item in rows if item.get("outcome") in RESOLVED]
        hits = sum(1 for item in resolved if item.get("outcome") == "target_first")
        out[role] = {
            "episodes": len(rows),
            "resolved": len(resolved),
            "target_first": hits,
            "rate": None if not resolved else hits / len(resolved),
        }
    return out


def _pair_dates(left: dict[str, list[dict]], right: dict[str, list[dict]]) -> dict:
    dates = sorted(set(left) | set(right))
    same_identity = 0
    same_event = 0
    same_role_order = 0
    changed_identity = 0
    changed_event = 0
    changed_role = 0
    score_changed = 0
    examples = []
    for day in dates:
        a = left.get(day) or []
        b = right.get(day) or []
        a_ids = [_identity_key(item) for item in a]
        b_ids = [_identity_key(item) for item in b]
        a_events = [_event_key(item) for item in a]
        b_events = [_event_key(item) for item in b]
        a_roles = [(item.get("role"), _identity_key(item)) for item in a]
        b_roles = [(item.get("role"), _identity_key(item)) for item in b]
        if a_ids == b_ids:
            same_identity += 1
        else:
            changed_identity += 1
            if len(examples) < 8:
                examples.append(
                    {
                        "date": day,
                        "left": [
                            {
                                "role": item.get("role"),
                                "pattern": item.get("pattern"),
                                "direction": item.get("direction"),
                                "wave": item.get("current_wave"),
                                "kind": item.get("kind"),
                                "score": item.get("score"),
                            }
                            for item in a
                        ],
                        "right": [
                            {
                                "role": item.get("role"),
                                "pattern": item.get("pattern"),
                                "direction": item.get("direction"),
                                "wave": item.get("current_wave"),
                                "kind": item.get("kind"),
                                "score": item.get("score"),
                            }
                            for item in b
                        ],
                    }
                )
        if a_events == b_events:
            same_event += 1
        else:
            changed_event += 1
        if a_roles == b_roles:
            same_role_order += 1
        else:
            changed_role += 1
        left_scores = {_identity_key(item): item.get("score") for item in a}
        right_scores = {_identity_key(item): item.get("score") for item in b}
        shared = set(left_scores) & set(right_scores)
        if any(left_scores[key] != right_scores[key] for key in shared):
            score_changed += 1
    n = len(dates)
    return {
        "dates": n,
        "same_identity_dates": same_identity,
        "changed_identity_dates": changed_identity,
        "same_event_dates": same_event,
        "changed_event_dates": changed_event,
        "same_role_order_dates": same_role_order,
        "changed_role_dates": changed_role,
        "score_changed_on_shared_identity_dates": score_changed,
        "identity_match_share": None if not n else same_identity / n,
        "examples": examples,
    }


def _common_dates_e3_e4(e3: dict[str, list[dict]], e4: dict[str, list[dict]]) -> dict:
    dates = sorted(set(e3) & set(e4))
    both = 0
    e3_only = 0
    e4_only = 0
    neither = 0
    same_primary_event = 0
    changed_primary_event = 0
    target_dist = []
    stop_dist = []
    examples = []

    def primary_forecast(rows: list[dict]) -> dict | None:
        for item in rows:
            if item.get("role") == "primary" and item.get("kind") == "developing_forecast":
                return item
        return None

    for day in dates:
        left = primary_forecast(e3[day])
        right = primary_forecast(e4[day])
        if left and right:
            both += 1
            if _event_key(left) == _event_key(right):
                same_primary_event += 1
            else:
                changed_primary_event += 1
                if len(examples) < 8:
                    examples.append(
                        {
                            "date": day,
                            "e3": {
                                "pattern": left.get("pattern"),
                                "direction": left.get("direction"),
                                "wave": left.get("current_wave"),
                                "target": (left.get("primary_target") or {}).get("price"),
                                "cancel": left.get("invalidation_price"),
                                "outcome": left.get("outcome"),
                            },
                            "e4": {
                                "pattern": right.get("pattern"),
                                "direction": right.get("direction"),
                                "wave": right.get("current_wave"),
                                "target": (right.get("primary_target") or {}).get("price"),
                                "cancel": right.get("invalidation_price"),
                                "outcome": right.get("outcome"),
                            },
                        }
                    )
            close = float(left["close"])
            t3 = (left.get("primary_target") or {}).get("price")
            t4 = (right.get("primary_target") or {}).get("price")
            if t3 is not None and t4 is not None:
                target_dist.append((abs(float(t3) - close), abs(float(t4) - close)))
            if left.get("invalidation_price") is not None and right.get("invalidation_price") is not None:
                stop_dist.append(
                    (
                        abs(close - float(left["invalidation_price"])),
                        abs(close - float(right["invalidation_price"])),
                    )
                )
        elif left and not right:
            e3_only += 1
        elif right and not left:
            e4_only += 1
        else:
            neither += 1

    def median_pair(pairs: list[tuple[float, float]]) -> dict:
        if not pairs:
            return {"n": 0, "left_median": None, "right_median": None}
        left = pd.Series([item[0] for item in pairs])
        right = pd.Series([item[1] for item in pairs])
        return {
            "n": len(pairs),
            "left_median": float(left.median()),
            "right_median": float(right.median()),
        }

    return {
        "common_dates": len(dates),
        "both_have_primary_forecast": both,
        "e3_only_primary_forecast": e3_only,
        "e4_only_primary_forecast": e4_only,
        "neither_primary_forecast": neither,
        "same_primary_event": same_primary_event,
        "changed_primary_event": changed_primary_event,
        "target_distance": median_pair(target_dist),
        "cancel_distance": median_pair(stop_dist),
        "examples": examples,
    }


def _resolved_on_common_primary(e3_eps: list[dict], e4_eps: list[dict]) -> dict:
    def index(rows: list[dict]) -> dict[str, dict]:
        out = {}
        for item in rows:
            if item.get("role") == "primary" and item.get("kind") == "developing_forecast":
                out[_day(item["formed_at"])] = item
        return out

    left = index(e3_eps)
    right = index(e4_eps)
    shared_days = sorted(set(left) & set(right))
    same_event_days = [day for day in shared_days if _event_key(left[day]) == _event_key(right[day])]
    resolved_same = [
        day
        for day in same_event_days
        if left[day].get("outcome") in RESOLVED and right[day].get("outcome") in RESOLVED
    ]
    hits_e3 = sum(1 for day in resolved_same if left[day].get("outcome") == "target_first")
    hits_e4 = sum(1 for day in resolved_same if right[day].get("outcome") == "target_first")
    return {
        "shared_primary_formation_dates": len(shared_days),
        "same_primary_event_on_formation": len(same_event_days),
        "resolved_same_event": len(resolved_same),
        "e3_target_first": hits_e3,
        "e4_target_first": hits_e4,
        "e3_rate": None if not resolved_same else hits_e3 / len(resolved_same),
        "e4_rate": None if not resolved_same else hits_e4 / len(resolved_same),
    }


def control_symbol(symbol: str) -> dict:
    episodes = _load_episodes(symbol)
    calendar = _calendar(symbol)
    observations = len(calendar)
    published = json.loads((STAGE_E / f"{symbol}_summary.json").read_text(encoding="utf-8"))
    funnels = {}
    roles = {}
    reproduced = {}
    expanded = {}
    expand_mismatches = {}
    for name in EXPERIMENTS:
        rows = episodes[name]
        funnels[name] = _funnel(rows, observations)
        roles[name] = _role_split(rows)
        summary = summarize(
            rows,
            observations,
            sum(item["observations"] for item in rows if item.get("kind") == "unlabeled"),
        )
        published_rate = published["summary"][name]["target_first"]
        reproduced[name] = {
            "published_count": published_rate["count"],
            "published_denominator": published_rate["denominator"],
            "recomputed_count": summary["target_first"]["count"],
            "recomputed_denominator": summary["target_first"]["denominator"],
            "match": published_rate["count"] == summary["target_first"]["count"]
            and published_rate["denominator"] == summary["target_first"]["denominator"],
        }
        if name != "E1":
            by_date, mismatches = _expand(rows, calendar)
            expanded[name] = by_date
            expand_mismatches[name] = mismatches
    return {
        "symbol": symbol,
        "observations": observations,
        "funnels": funnels,
        "roles": roles,
        "reproduced": reproduced,
        "expand_mismatches": expand_mismatches,
        "e3_vs_e5": _pair_dates(expanded["E3"], expanded["E5"]),
        "e4_vs_e6": _pair_dates(expanded["E4"], expanded["E6"]),
        "e3_vs_e4_dates": _common_dates_e3_e4(expanded["E3"], expanded["E4"]),
        "e3_vs_e4_primary_episodes": _resolved_on_common_primary(episodes["E3"], episodes["E4"]),
        "e3_expired_more_than_target": funnels["E3"]["expired_more_often_than_target"],
        "e3_primary_vs_alternate": roles["E3"],
    }


def main() -> None:
    require_original_rules()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {symbol: control_symbol(symbol) for symbol in ("SBER", "IMOEX")}
    path = OUT / "control_stage_e.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
    for symbol, payload in report.items():
        print(symbol, "reproduced", {name: row["match"] for name, row in payload["reproduced"].items()})
        print(
            " E3/E5 identity",
            payload["e3_vs_e5"]["same_identity_dates"],
            "/",
            payload["e3_vs_e5"]["dates"],
            "role changes",
            payload["e3_vs_e5"]["changed_role_dates"],
            "score changes",
            payload["e3_vs_e5"]["score_changed_on_shared_identity_dates"],
        )
        print(
            " E4/E6 identity",
            payload["e4_vs_e6"]["same_identity_dates"],
            "/",
            payload["e4_vs_e6"]["dates"],
            "role changes",
            payload["e4_vs_e6"]["changed_role_dates"],
        )
        print(" E3/E4", payload["e3_vs_e4_dates"])
        print(" expand mismatches", payload["expand_mismatches"])


if __name__ == "__main__":
    main()
