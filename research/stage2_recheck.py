"""Повторная сверка контрольного состояния этапа 2. Только чтение."""
from __future__ import annotations

import json
from pathlib import Path

from research.stage2_baseline import collect

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "docs" / "ELLIOTT_STAGE2_BASELINE.json").read_text(encoding="utf-8"))


def main() -> None:
    now = collect()
    diffs = []
    for key in ("stage_e", "stage_e1", "trader"):
        if now[key]["tree_sha256"] != BASELINE[key]["tree_sha256"]:
            diffs.append(key)
    for name, digest in BASELINE["te_rule_files"].items():
        if now["te_rule_files"][name] != digest:
            diffs.append(name)
    for symbol in BASELINE["frozen_symbols"]:
        if now["frozen_markets"][symbol].get("sha256") != BASELINE["frozen_markets"][symbol].get("sha256"):
            diffs.append(f"market:{symbol}")
        if now["frozen_derived"][symbol].get("sha256") != BASELINE["frozen_derived"][symbol].get("sha256"):
            diffs.append(f"derived:{symbol}")
    for before, after in zip(BASELINE["imoex2_bad_candles"], now["imoex2_bad_candles"]):
        if before != after:
            diffs.append(f"imoex2:{before['date']}")
    for key in ("LOOKBACK", "FINE_LOOKBACK", "MAX_SEARCH_SWINGS", "MAX_SKIP_PIVOTS", "MAX_HYPOTHESES", "RULES_VERSION"):
        if now["config"][key] != BASELINE["config"][key]:
            diffs.append(f"config:{key}")
    active = {}
    for symbol in BASELINE["active_symbols"]:
        before = BASELINE["active_markets_before"][symbol]
        after = now["active_markets_before"][symbol]
        active[symbol] = {
            "sha256_before": before.get("sha256"),
            "sha256_now": after.get("sha256"),
            "changed": before.get("sha256") != after.get("sha256"),
            "candles_before": before.get("candles"),
            "candles_now": after.get("candles"),
        }
    print(json.dumps({
        "diffs": diffs,
        "protected_file_hashes_match": not diffs,
        "historical_wal_captured": False,
        "active_markets": active,
        "imoex2_bad": now["imoex2_bad_candles"],
        "rules": now["config"]["RULES_VERSION"],
        "search": {key: now["config"][key] for key in ("LOOKBACK", "FINE_LOOKBACK", "MAX_SEARCH_SWINGS", "MAX_SKIP_PIVOTS", "MAX_HYPOTHESES")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
