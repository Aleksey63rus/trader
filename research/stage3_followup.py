"""Повтор на снимках этапа 3. Диагностическая очередь не участвует в рабочем отборе."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analysis.count_engine import _ends_at_swing
from analysis.impulse_te import rank_counts
from analysis.search_trace import rank_id
from analysis.wave_chain import prior_chains
from research.stage3_evidence import excluded, queue_map
from research.stage3_links import geometry, inspect_copy
from research.stage3_review import DATES, digest, preserve, read_verified, result_hash
from web.wave_review import daily_comparison, review_links


def compare_queue(ranked, queues, latest):
    """Сохраняем первые три и число мест. Сопоставляем формы у самых поздних границ."""
    original = [i for i, queue in queues.items() if queue == "последняя точка"]
    keep = original[:3]
    complete = [ranked[i - 1] for i in keep if ranked[i - 1].status == "complete"]
    if not complete or len(keep) == len(original) or latest is None:
        return original, list(original)
    start = max(complete, key=lambda c: c.points[0]["idx"]).points[0]
    patterns = {c.pattern for c in complete if c.points[0] == start}
    for i, candidate in enumerate(ranked, 1):
        if i in queues and i not in original:
            continue
        if (i in keep or excluded(candidate) or candidate.status != "complete"
                or candidate.pattern in patterns or not _ends_at_swing(candidate, latest)):
            continue
        if candidate.points[0] == start:
            keep.append(i)
            if len(keep) == len(original):
                break
    keep.extend(i for i in original if i not in keep)
    return original, keep[:len(original)]


def sample(job):
    folder, symbol, day = job
    _, prefix, data, receipt, _ = read_verified(folder, symbol, day)
    counts, pool, report = data["counts"], data["found"], data["extra"]["report"]
    ident = f"{symbol}_{day}"
    old = json.loads((folder / "cases" / f"{ident}.json").read_bytes())
    if old["proof"] != receipt:
        raise ValueError("Не совпали контрольные суммы")
    comparison = daily_comparison(counts, prefix, report)
    if not comparison or [row["tail"] for row in comparison["rows"]] != [
            card["tail"] for card in old["accepted"][:len(counts)]]:
        raise ValueError(f"Изменились границы {ident}")

    raw = prior_chains(counts, pool, history=prefix, symbol=symbol, timeframe="D")
    checked = review_links(counts, raw, prefix)
    chain = old["chain"]
    archived = chain["links"][:chain["in_pool"]]
    if len(raw[0]) != len(archived):
        raise ValueError(f"Другая исходная цепочка {ident}")
    for a, b in zip(raw[0], archived):
        if (a.pattern != b["pattern"] or [q["idx"] for q in a.points] != [q["idx"] for q in b["points"]]):
            raise ValueError(f"Другие точки {ident}")
    first_error = next((i for i, item in enumerate(archived) if item["status"] == "invalid"), len(archived))
    if len(checked[0]) != first_error or bool(checked[0].stop) != (first_error < len(archived)):
        raise ValueError(f"Не совпала граница первого нарушения {ident}")
    if any(c.status == "invalid" or c.checklist_verdict == "fail" or any(
            rule["result"] == "FAIL" for rule in c.rule_results) for chain_ in checked for c in chain_):
        raise ValueError(f"Показано недопустимое звено {ident}")

    ranked = rank_counts(pool, last_price=float(prefix.close.iloc[-1]))
    queues = queue_map(ranked, report)
    original, trial = compare_queue(ranked, queues, report["latest_swing"])
    if (len(original) != len(set(trial)) or len(original) != len(trial)
            or set(trial) & (set(queues) - set(original))):
        raise ValueError("Нарушен бюджет")
    positions = {rank_id(item): i for i, item in enumerate(ranked, 1)}
    shown = [positions[rank_id(c)] for c in counts]
    added = []
    _, structure = geometry(prefix)
    for i in trial:
        if i not in original:
            c = inspect_copy(ranked[i - 1], structure)
            added.append({"id": i, "pattern": c.pattern, "verdict": c.checklist_verdict, "status": c.status,
                          "structure": c.structure_confirmed, "points": [p["idx"] for p in c.points],
                          "unknown": [r["rule"] for r in c.rule_results if r["result"] == "UNKNOWN"]})
    if shown != old["shown"] or result_hash(data) != receipt["cached"]:
        raise ValueError(f"Исходный расчёт изменён {ident}")
    return {"key": ident, "baseline": receipt["cached"], "comparison": comparison,
            "history": [{"before": len(a), "after": len(b), "stop": b.stop} for a, b in zip(raw, checked)],
            "primary_invalid": sum(c["status"] == "invalid" for c in archived),
            "shown": shown, "recent": original, "trial": trial, "added": added,
            "displaced": [i for i in shown if i in original and i not in trial]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    jobs = [(args.folder, sym, day) for sym in ("GAZP", "IMOEX2", "SBER") for day in DATES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(sample, jobs))
    preserve(args.destination / "comparison.json", results)
    print("Срезов", len(results), "SHA-256", digest(results))


if __name__ == "__main__":
    main()
