"""Проверка вероятности по протоколу docs/PROBABILITY_AUDIT_PROTOCOL.md. Допуск не выдаётся автоматически."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence import RESULTS, validation_summary
from analysis.probability import baseline_frequency, load_market_episodes, split_validation

OUT = ROOT / "research" / "probability_v1"
TICKERS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)


def non_overlapping(episodes):
    chosen = []
    busy_until = None
    for item in sorted(episodes, key=lambda row: (row.issued, row.key)):
        if item.outcome not in RESULTS or item.horizon_end is None:
            continue
        if busy_until is not None and item.issued <= busy_until:
            continue
        chosen.append(item)
        busy_until = item.horizon_end
    return chosen


def block_interval(episodes, draws: int = 400, block: int = 60) -> dict | None:
    if not episodes:
        return None
    dates = sorted({item.issued for item in episodes})
    if len(dates) < 2:
        return None
    rng = random.Random(20261219)
    values = []
    for _ in range(draws):
        sample = []
        while len(sample) < len(dates):
            start = rng.randrange(0, len(dates))
            sample.extend(dates[start:start + block])
        chosen = set(sample[: len(dates)])
        rows = [item for item in episodes if item.issued in chosen]
        if not rows:
            continue
        values.append(sum(1 for item in rows if item.outcome == "target_first") / len(rows))
    if len(values) < 50:
        return None
    values.sort()
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(0.975 * (len(values) - 1))]
    return {"low": low, "high": high, "half_width": (high - low) / 2, "draws": len(values), "block_days": block}


def group_rate(development, group) -> float | None:
    rows = [item for item in development if item.group == group]
    if not rows:
        return None
    return sum(1 for item in rows if item.outcome == "target_first") / len(rows)


def audit_symbol(symbol: str) -> dict:
    episodes, meta = load_market_episodes(symbol)
    if not episodes:
        return {"symbol": symbol, "status": "нет расчёта", "published_validated": False}
    parts = split_validation(episodes)
    development = non_overlapping(parts["development"])
    test = non_overlapping(parts["test"])
    interval = block_interval(test)
    base = baseline_frequency(development)
    records = []
    if base is not None:
        for item in test:
            predicted = group_rate(development, item.group)
            if predicted is None:
                predicted = base
            records.append((item.key, predicted, base, item.outcome))
    metrics = validation_summary(records) if records else validation_summary([])
    hits = sum(1 for item in test if item.outcome == "target_first")
    applicable = len(parts["test"])
    return {
        "symbol": symbol,
        "snapshot": meta.get("snapshot"),
        "development_n": len(development),
        "test_n": len(test),
        "test_hits": hits,
        "coverage": (len(test) / applicable) if applicable else None,
        "baseline": base,
        "brier": metrics["brier"],
        "base_brier": metrics["base_brier"],
        "calibration_mae": metrics["calibration_mae"],
        "calibration": metrics["calibration"],
        "block_interval": interval,
        "published_validated": False,
        "reason": "Просмотренная история и текущая проверка не дают допуск к публикации процента.",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = [audit_symbol(symbol) for symbol in TICKERS]
    path = OUT / "audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ready = sum(1 for item in report if item.get("status") != "нет расчёта")
    print("audited", ready, "of", len(TICKERS), "wrote", path)


if __name__ == "__main__":
    main()
