"""Проверка исторических частот по времени. Протокол: docs/STAGE_E1_PROTOCOL.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence import validation_summary
from analysis.probability import baseline_frequency, frequency_ready, load_market_episodes, split_validation
from research.archive_guard import require_original_rules

OUT = ROOT / "research" / "stage_e1"
MARKETS = OUT / "markets"


def validate_symbol(symbol: str) -> dict:
    episodes, meta = load_market_episodes(symbol)
    parts = split_validation(episodes)
    development = parts["development"]
    test = parts["test"]
    base = baseline_frequency(development)
    records = []
    for item in test:
        group_rows = [row for row in development if row.group == item.group]
        counts_n = len(group_rows)
        hits = sum(1 for row in group_rows if row.outcome == "target_first")
        if not frequency_ready(hits, counts_n) or base is None:
            continue
        records.append((item.key, hits / counts_n, base, item.outcome))
    summary = validation_summary(records) if records else {"n": 0, "brier": None, "base_brier": None, "calibration": [], "calibration_mae": None}
    passes_unadjusted_screen = (
        summary["n"] > 0
        and summary["brier"] is not None
        and summary["base_brier"] is not None
        and summary["brier"] <= summary["base_brier"]
        and summary["calibration_mae"] is not None
        and summary["calibration_mae"] <= 0.10
        and frequency_ready(sum(1 for item in test if item.outcome == "target_first"), len(test))
    )
    return {
        "symbol": symbol,
        "snapshot": meta.get("snapshot"),
        "development_n": len(development),
        "test_n": len(test),
        "baseline": base,
        # Перекрытие окон и разброс по блокам здесь ещё не проверяются.
        "published_validated": False,
        "passes_unadjusted_screen": passes_unadjusted_screen,
        "validation": summary,
        "note": "Предварительная проверка не учитывает зависимость перекрывающихся окон. Допуск к публикации не установлен.",
    }


def main() -> None:
    require_original_rules()
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = sorted({path.name.split("_")[0] for path in MARKETS.glob("*_summary.json")})
    report = {symbol: validate_symbol(symbol) for symbol in symbols}
    path = OUT / "validation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
    for symbol, row in report.items():
        print(symbol, "dev", row["development_n"], "test", row["test_n"], "validated", row["published_validated"])


if __name__ == "__main__":
    main()
