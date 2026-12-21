"""Повторная сверка этапа E без перезаписи сохранённых файлов stage_e1."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.history import WARMUP_BARS as W, load_history
from research.verify_stage_e import EXPECTED, OUT, SOURCE, check, compare, read, verify

DEST = ROOT / "research" / "delivery"
DEST.mkdir(parents=True, exist_ok=True)


def main() -> None:
    import csv

    with (OUT / "rankings.csv").open(encoding="utf8") as fp:
        rankings = list(csv.DictReader(fp))
    for file, digest in read(OUT / "inputs.json")["sha256"].items():
        if file.startswith(("research/stage_e/", "data/research/", "docs/STAGE_E_")):
            check(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    report = {}
    for symbol in EXPECTED:
        history = load_history(symbol)[0]
        episodes = read(SOURCE / f"{symbol}_episodes.json")
        rows = [row for row in rankings if row["symbol"] == symbol]
        check([row["date"] for row in rows] == [str(stamp.date()) for stamp in history.index[W:]], symbol)
        report[symbol] = {
            "funnels": verify(symbol, history, episodes),
            "pairs": {a + "-" + b: compare(episodes, rows, a, b) for a, b in (("E3", "E5"), ("E4", "E6"), ("E3", "E4"))},
        }
        print(symbol, "ok")
    path = DEST / "stage_e_recheck.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
