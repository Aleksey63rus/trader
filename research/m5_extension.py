"""Собрать или повторно проверить локальную ведомость. Никаких запросов будущих котировок."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from uuid import uuid4

from backtesting.pilot_input import OUTPUT, SNAPSHOT, capture_calendar
from market_data.m5_forward import status
from market_data.m5_iss import FROM, HOME, THROUGH
from market_data.snapshots import HOME as M1, checksum, digest, encode, readonly, verify
from research.m1 import csv_bytes, save
from research.m5 import statements
from research.m5_expiry import VERSION, compare, grid
from research.m5_history import survey
from research.m5_verify import check_symbol
from web.routers.m5_extension import TABLES, load, render


def confirm(results):
    folder = M1 / "snapshots" / SNAPSHOT
    verify(folder)
    calendar = capture_calendar(OUTPUT)["data"]["sessions"]
    counts = Counter()
    for symbol in ("SBER", "GAZP"):
        with closing(readonly(folder / (symbol + ".sqlite"))) as db:
            counts.update(check_symbol(db, symbol, results, expiry=True))
    for trial, origin, hours in grid():
        item = results[trial.key]
        if (item["hours"] != hours or item["profile"] != origin.profile
                or item["metrics"]["daily_proof"] != digest(item["curve"])):
            raise ValueError("Изменены условия или дневные результаты")
        for row in item["curve"]:
            for move in row["events"]:
                if move["kind"] != "buy":
                    continue
                signal = move["source"].split("/")[1]
                first = next((d for d in calendar[move["symbol"]] if d > signal), None)
                if first != row["day"]:
                    raise ValueError("Пропущено первое открытие")
    return dict(counts)


def assemble():
    report = compare()
    report["verification"] = confirm(report["results"])
    history, daily, signals, events, requests = survey()
    trial_data = statements(report)
    comparison, years = [], []
    for key, item in report["results"].items():
        control = item["vs_control"] or {}
        comparison.append(dict(trial=key, **item["metrics"], hours=item["hours"], delta=item["delta"],
                               passive=item["hold"], cash_pct=item["cash"], passive_dd=item["hold_dd"],
                               annual_control=control.get("annual_difference"), lower_control=control.get("lower"),
                               annual_hold=item["vs_hold"]["annual_difference"], lower_hold=item["vs_hold"]["lower"],
                               tests=report["tests"]))
        item["moves"] = [dict(day=r["day"], **e) for r in item.pop("curve") for e in r["events"]
                         if e["kind"] in ("buy", "sell", "expired", "blocked")]
    for symbol, data in history["symbols"].items():
        for year, summary in data["annual"].items():
            years.append(dict(symbol=symbol, year=year, **summary))
    tables = dict(comparison=comparison, daily=trial_data["daily"], events=trial_data["events"],
                  years=years, history=daily, corporate=events, sources=requests, opportunities=signals)
    files = {name + ".csv": csv_bytes(rows) for name, rows in tables.items()}
    if set(files) != set(TABLES) or not all(files.values()):
        raise ValueError("Неполный набор таблиц М5")
    report.update(version=VERSION, history=history, start=FROM, through=THROUGH, admission=False,
                  files={name: sha256(data).hexdigest() for name, data in files.items()})
    return report, files


def publish():
    report, files = assemble()
    proof = digest(report)
    path = HOME / proof
    path.mkdir(exist_ok=True, parents=True)
    for name, data in files.items():
        save(path / name, data)
    save(path / "report.json", encode(report))
    progress = status(verify=True)
    html = render(report, proof, progress, offline=True)
    edition = path / digest(html)
    edition.mkdir(exist_ok=True)
    save(edition / "index.html", html.encode("utf8"))
    save(edition / "progress.json", encode(progress))
    for dest, value in ((path / "edition", edition.name), (HOME / "published", proof)):
        pending = dest.with_name(uuid4().hex + ".tmp")
        save(pending, value.encode("ascii"))
        pending.replace(dest)
    print(edition / "index.html", report["verification"], report["balances"])


def verify_report():
    saved, proof = load(HOME)
    report, files = assemble()
    path = HOME / proof
    if proof != digest(report) or report != saved:
        raise ValueError("Отличается повторный расчёт")
    for name in files:
        if checksum(path / name) != report["files"][name]:
            raise ValueError(f"Изменена таблица {name}")
    code = (path / "edition").read_text(encoding="ascii")
    if len(code) != 64 or not all(c in "0123456789abcdef" for c in code):
        raise ValueError("Неверное издание")
    edition = path / code
    progress = json.loads((edition / "progress.json").read_bytes())
    html = render(saved, proof, progress, offline=True)
    if digest(html) != code or (edition / "index.html").read_bytes() != html.encode("utf8"):
        raise ValueError("Изменена автономная ведомость")
    current = status(verify=True)
    if current["plan"] != report["protocol"]:
        raise ValueError("Несогласованный план накопления")
    print(proof, report["verification"], report["ledger"], current["parts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify_report()
    else:
        publish()
