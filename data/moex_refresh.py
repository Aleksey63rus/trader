"""Забор свечей Мосбиржи в локальные базы.

Дневной запуск в 13:00 МСК, вечерний в 18:00 МСК, ночной в 02:00 МСК.
Ряды тикеров не склеиваются. Нулевой объём не заменяется оборотом.
Более поздние свечи, уже лежащие в базе, не удаляются.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.market_periods import moscow_now

LOADER = ROOT / "data" / "load_markets.py"
SPEC = importlib.util.spec_from_file_location("load_markets", LOADER)
load_markets = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(load_markets)

OUT = ROOT / "data" / "markets"
LOCK = OUT / "refresh.lock"
LOG = OUT / "schedule_log.jsonl"
RUN_LOG = OUT / "schedule_runs.log"

# Московское время. Компьютер может жить в другом поясе.
SLOTS = {
    "day": "13:00",
    "evening": "18:00",
    "night": "02:00",
    "backfill": "backfill",
    "manual": "manual",
}


def local_clock_for_moscow(hhmm: str, *, local_offset_hours: float, moscow_offset_hours: float = 3) -> str:
    hour, minute = (int(part) for part in hhmm.split(":"))
    total = hour * 60 + minute + int(round((local_offset_hours - moscow_offset_hours) * 60))
    total %= 24 * 60
    return f"{total // 60:02d}:{total % 60:02d}"


def _lock():
    OUT.mkdir(parents=True, exist_ok=True)
    handle = LOCK.open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Забор данных уже идёт.") from exc
    return handle


def _unlock(handle) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def refresh_all(*, till: str, slot: str, start_from: str | None = None, symbols: tuple[str, ...] | None = None) -> dict:
    requested = symbols or load_markets.TICKERS
    names = []
    skipped = []
    for ticker in requested:
        if ticker in load_markets.TICKERS:
            names.append(ticker)
        else:
            skipped.append(ticker)
    started = moscow_now()
    rows = []
    failed = []
    for ticker in skipped:
        item = {"ticker": ticker, "till": till, "slot": slot, "status": "frozen",
                "error": "Инструмент снят с рабочего контура и не обновляется."}
        rows.append(item)
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(item, ensure_ascii=False), flush=True)
    for ticker in names:
        item = {"ticker": ticker, "till": till, "slot": slot, "status": "ok"}
        try:
            hourly = load_markets.refresh_ticker(ticker, till=till, start_from=start_from)
            minutes = load_markets.refresh_short_intervals(ticker, till=till, start_from=start_from)
            item.update({
                "added_daily": hourly["added_daily"],
                "added_hourly": hourly["added_hourly"],
                "daily_end": hourly["daily_end"],
                "hourly_end": hourly["hourly_end"],
                "added_minutes": minutes["added"],
                "minute_ends": minutes["ends"],
                "derived_periods": minutes.get("derived_periods", hourly.get("derived_periods")),
            })
        except Exception as exc:
            item["status"] = "error"
            item["error"] = str(exc)
            failed.append(ticker)
        rows.append(item)
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(item, ensure_ascii=False), flush=True)
        time.sleep(0.2)
    summary = {
        "slot": slot,
        "till": till,
        "start_from": start_from,
        "started_moscow": str(started),
        "finished_moscow": str(moscow_now()),
        "failed": failed,
        "tickers": len(rows),
    }
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


def forward_after_night(args) -> None:
    """Отдельный сбор М5 только на ПК с включённым архивом новых сессий."""
    if args.slot != "night" or args.symbols or args.start_from or args.till:
        return
    folder = ROOT / "data" / "journals" / "m5" / "forward"
    if not (folder / "enabled.json").is_file():
        return
    try:
        from market_data.m5_forward import collect
        result = collect(folder)
        print(json.dumps({"m5_archive": result}, ensure_ascii=False), flush=True)
    except Exception as exc:
        # Сбой отдельной выгрузки не меняет статус обновления графиков.
        print(json.dumps({"m5_archive_error": type(exc).__name__}), flush=True)
        return
    if (ROOT / "data/journals/m678/exit_forward/active.json").is_file():
        try:
            from research.exit_forward import collect as collect_h2
            record = collect_h2()
            print(json.dumps({"h2_through": record["latest"], "h2_proof": record["proof"]}), flush=True)
        except Exception as exc:
            print(json.dumps({"h2_error": type(exc).__name__}), flush=True)
            return
        if (ROOT / "data/journals/m678/fractal_paper/active.json").is_file():
            try:
                from research.fractal_paper import collect as collect_h3
                paper = collect_h3()
                print(json.dumps({"h3_through": paper["through"], "h3_proof": paper["proof"]}), flush=True)
            except Exception as exc:
                print(json.dumps({"h3_error": type(exc).__name__}), flush=True)
        if (ROOT / "data/journals/m678/management_paper/active.json").is_file():
            try:
                from research.management_forward import collect as collect_h6
                record = collect_h6()
                print(json.dumps({"h6_through": record["through"], "h6_proof": record["proof"]}), flush=True)
            except Exception as exc:
                print(json.dumps({"h6_error": type(exc).__name__}), flush=True)
        if (ROOT / "data/journals/m678/selection_paper/active.json").is_file():
            try:
                from research.selection_forward import collect as collect_h7
                record = collect_h7()
                print(json.dumps({"h7_through": record["through"], "h7_proof": record["proof"]}), flush=True)
            except Exception as exc:
                print(json.dumps({"h7_error": type(exc).__name__}), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Забор свечей Мосбиржи")
    parser.add_argument("--slot", choices=sorted(SLOTS), default="manual")
    parser.add_argument("--till")
    parser.add_argument("--from", dest="start_from")
    parser.add_argument("--symbols")
    parser.add_argument("--print-times", action="store_true")
    args = parser.parse_args(argv)
    if args.print_times:
        offset = datetime.now().astimezone().utcoffset()
        local_hours = offset.total_seconds() / 3600 if offset else 0
        for name in ("day", "evening", "night"):
            print(f"{name} {SLOTS[name]} MSK -> {local_clock_for_moscow(SLOTS[name], local_offset_hours=local_hours)} local")
        return 0
    till = args.till or moscow_now().strftime("%Y-%m-%d")
    symbols = tuple(part.strip().upper() for part in args.symbols.split(",")) if args.symbols else None
    handle = _lock()
    try:
        summary = refresh_all(till=till, slot=args.slot, start_from=args.start_from, symbols=symbols)
    finally:
        _unlock(handle)
    forward_after_night(args)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
