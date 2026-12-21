"""Повторное ранжирование опубликованных троек E3–E6 на каждом дневном префиксе.

Запуск из корня: python -m research.replay_stage_e
Поиск отброшенных кандидатов здесь не повторяется. На первом дне каждого
эпизода сверяются поля, по которым возможна проверка реконструкции.
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

from analysis.count_engine import _apply_context, _htf_primary, _refresh_structure
from analysis.history import ROOT, WARMUP_BARS, load_history, snapshot_id, snapshot_path
from analysis.impulse_te import evaluate_impulse, rank_counts
from analysis.indicators import calc_atr
from analysis.mtf import weekly_from_daily
from analysis.research_e import EXPERIMENTS, freeze_hypothesis
from analysis.swing_detector import SwingPoint, find_swings
from config import ATR_PERIOD, FINE_LOOKBACK
from research.archive_guard import require_original_rules

SOURCE = ROOT / "research/stage_e"
OUT = ROOT / "research/stage_e1"
MODES = ("E3", "E4", "E5", "E6")


def expand(rows: list[dict], frame) -> list[list[dict]]:
    days = [[] for _ in frame.index]
    for row in rows:
        i = row["formed_idx"]
        end = i + row["observations"]
        if (str(frame.index[i]) != row["formed_at"] or str(frame.index[end-1]) != row["last_seen"]
                or row["observations"] < 1 or i < WARMUP_BARS):
            raise ValueError(f"Неверный интервал наблюдения {row['formed_at']}")
        for day in days[i:end]:
            if row["kind"] != "unlabeled":
                day.append(row)
    return days


def _rebuild(row, frame, fine, atr):
    if row["pattern"] != "impulse":
        raise ValueError("Реконструкция рассчитана только на импульсы данного снимка")
    points = [SwingPoint(**p) for p in row["points"]]
    count = evaluate_impulse(points, points, frame, symbol=row["symbol"], fine_swings=fine, atr=atr)
    if count is None:
        raise ValueError(row["episode_id"])
    _refresh_structure(count, fine, frame, atr)
    return count


def _chunk(task):
    symbol, start, end = task
    history = load_history(symbol)[0]
    snapshot = snapshot_id(snapshot_path(symbol)[0])
    episodes = json.loads((SOURCE / f"{symbol}_episodes.json").read_text(encoding="utf8"))
    days = {m: expand(episodes[m], history) for m in MODES}
    frame = history.reset_index(names="datetime")
    atr = calc_atr(frame, ATR_PERIOD)
    output = []
    for i in range(start, end):
        prefix = frame.iloc[:i+1]
        weekly = weekly_from_daily(history.iloc[:i+1])
        parent = _htf_primary(weekly, symbol, use_cache=True) if len(weekly) else None
        fine = find_swings(prefix, lookback=FINE_LOOKBACK)
        close = float(prefix["close"].iloc[-1])
        base = {}
        decisions = {}
        day = dict(symbol=symbol, date=str(history.index[i].date()), idx=i,
                   weeks=len(weekly), parent=int(parent is not None),
                   confirmed=int(bool(parent and parent.structure_confirmed)))
        for m in MODES:
            counts = []
            ids = {}
            records = {}
            for row in days[m][i]:
                key = row["episode_id"]
                if key not in base:
                    base[key] = _rebuild(row, prefix, fine, float(atr.iloc[i]))
                count = deepcopy(base[key])
                _apply_context(count, prefix, fine, parent if EXPERIMENTS[m]["mtf"] else None)
                counts.append(count)
                ids[id(count)] = key
                records[key] = row
            ordered = rank_counts(counts, close, mode=EXPERIMENTS[m]["rank_mode"])
            decisions[m] = {ids[id(c)]: c for c in ordered}
            for rank, (key, count) in enumerate(decisions[m].items()):
                row = records[key]
                if row["formed_idx"] != i:
                    continue
                count.role = "primary" if rank == 0 else "alternate"
                frozen = freeze_hypothesis(count, formed_at=str(history.index[i]), formed_idx=i, close=close)
                for field in ("role", "episode_id", "kind", "guidelines_hit", "rule_results", "score",
                              "score_coverage", "primary_target", "invalidation_price", "points"):
                    if frozen[field] != row[field] or row["data_snapshot_id"] != snapshot:
                        raise ValueError((symbol, m, i, key, field, frozen[field], row[field]))
            day[m] = " ".join(decisions[m])
        for left, right in (("E3", "E5"), ("E4", "E6")):
            a, b = decisions[left], decisions[right]
            day[right+"_score_changes"] = sum(a[k].score != b[k].score for k in a.keys() & b.keys())
            day[right+"_coverage_changes"] = sum(a[k].score_coverage != b[k].score_coverage for k in a.keys() & b.keys())
            day[right+"_weekly"] = " ".join(
                next(g["result"] for g in c.guidelines_hit if g["name"] == "htf_alignment")
                for c in b.values()
            )
        output.append(day)
    return output


def main():
    require_original_rules()
    jobs = []
    for symbol in ("SBER", "IMOEX"):
        n = len(load_history(symbol)[0])
        jobs.extend((symbol, start, min(start+160, n)) for start in range(WARMUP_BARS, n, 160))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for job, part in zip(jobs, pool.map(_chunk, jobs)):
            print(job, len(part), flush=True)
            rows.extend(part)
    OUT.mkdir(exist_ok=True)
    with (OUT / "rankings.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
