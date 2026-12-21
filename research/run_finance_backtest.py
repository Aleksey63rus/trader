"""Условная проверка без срока на проверенных дневных снимках.

Новые прогоны пишутся в отдельные каталоги. Старые результаты этапа F не меняются.
"""
from __future__ import annotations

import json
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.data_fingerprint import data_slice_id
from analysis.event_research import code_fingerprint, verified_research
from analysis.finance_backtest import buy_and_hold, simulate_scenario
from analysis.history import load_sqlite_daily, market_db_path, quality_report
from analysis.ohlcv_snapshot import snapshot_record
from analysis.paper import PaperBroker
from analysis.scenario_timeline import LIVE_POLICY, timeline
from config import RULES_VERSION

OUT = ROOT / "research" / "finance_event_v1"
UNSUPPORTED = {"IMOEX", "IMOEX2", "IMOEXF"}


def finance_code_fingerprint() -> str:
    digest = hashlib.sha256(code_fingerprint().encode("ascii"))
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def run_symbol(symbol: str) -> dict:
    symbol = symbol.upper()
    if symbol in UNSUPPORTED:
        return {"symbol": symbol, "status": "not_supported",
                "note": "Индекс не является акцией; для фьючерса нужна отдельная модель контракта и фандинга."}
    version = finance_code_fingerprint()
    frame = load_sqlite_daily(symbol)
    loaded = verified_research(symbol, frame)
    if (loaded is None or quality_report(frame, symbol).get("bad_ohlc") != 0
            or loaded[0].get("bars") != len(frame) or loaded[0].get("daily_data_sha256") != data_slice_id(frame)):
        return {"symbol": symbol, "status": "unverified_snapshot",
                "note": "Нет исследования без срока с подтверждённым дневным срезом и журналом."}
    meta, rows = loaded
    recorded_snapshot = meta["snapshot"]
    usable = [row for row in rows if row.get("kind") != "unlabeled"]
    issues, by_id = timeline(frame, rows, policy=LIVE_POLICY)
    source_rows = {}
    for row in usable:
        issue = by_id.get(row.get("episode_id"))
        if issue is not None and issue.index == row.get("formed_idx"):
            source_rows.setdefault(issue.key, row)

    account = PaperBroker()
    trades = []
    skipped_overlap = skipped_short = skipped_open = 0
    busy_until = -1
    for item in issues:
        row = source_rows.get(item.key)
        if (row is None or item.role != "primary" or item.target is None or item.invalidation is None
                or item.outcome not in {"pending", "target_first", "invalidated", "ambiguous"}):
            continue
        if row.get("direction") != "UP":
            # Наличие и стоимость короткой продажи на историческую дату неизвестны.
            skipped_short += 1
            continue
        if item.index + 1 <= busy_until:
            skipped_overlap += 1
            continue
        result = simulate_scenario(frame, {
            "episode_id": item.key, "formed_idx": item.index, "direction": row["direction"],
            "target": item.target, "cancel": item.invalidation, "boundary": item.boundary,
        }, lot=1, broker=account)
        result["episode_id"] = item.key
        result["formed_at"] = str(frame.index[item.index])
        if result["status"] == "missed_at_open":
            skipped_open += 1
            continue
        if result.get("entry_idx") is not None and result.get("exit_idx") is not None:
            result["baseline"] = buy_and_hold(frame, result["entry_idx"], result["exit_idx"], lot=1)
            busy_until = result["exit_idx"]
        trades.append(result)
        if result["status"] in {"pending", "incomplete"}:
            break  # Позиция остаётся открытой; следующую задним числом не открываем.

    closed = [item for item in trades if item.get("pnl") is not None]
    if finance_code_fingerprint() != version:
        raise RuntimeError("Код финансового расчёта изменился во время прогона.")
    return {
        "symbol": symbol, "status": "ok", "policy": LIVE_POLICY,
        "snapshot": snapshot_record(market_db_path(symbol), symbol, "D", frame),
        "source_snapshot": recorded_snapshot,
        "source_episodes_sha256": meta["episodes_sha256"], "financial_code_sha256": version,
        "trades": len(trades), "resolved": len(closed),
        "ambiguous": sum(item["status"] == "ambiguous" for item in closed),
        "pending": sum(item["status"] in {"pending", "incomplete"} for item in trades),
        "pnl": sum(item["pnl"] for item in closed) if closed else None,
        "baseline_pnl": sum(item["baseline"]["pnl"] for item in closed) if closed else None,
        "skipped_overlap": skipped_overlap, "skipped_short": skipped_short, "skipped_open": skipped_open,
        "raw_trades": trades, "lot_assumption": 1,
        "note": ("Условная проверка одной бумаги и одной позиции; короткие продажи не моделируются. "
                 "Лотность, ликвидность, дивиденды и корпоративные действия не проверены."),
        "protocol": "docs/SCENARIO_EVENT_POLICY.md",
    }


def main() -> None:
    symbols = [symbol.upper() for symbol in sys.argv[1:]] or ["X5", "OZPH"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    destination = OUT / run_id
    destination.mkdir(parents=True, exist_ok=False)
    report = []
    for symbol in symbols:
        item = run_symbol(symbol)
        (destination / f"{symbol}.json").write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
        report.append({key: value for key, value in item.items() if key != "raw_trades"})
        print(symbol, item.get("status"), item.get("resolved"), item.get("pnl"))
    (destination / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Отдельный прогон:", destination)


if __name__ == "__main__":
    main()
