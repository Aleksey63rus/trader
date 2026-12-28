"""Локальная сборка М1 из неизменяемого снимка. Не изменяет рабочие цены."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
from uuid import uuid4

from market_data.inventory import audit
from market_data.report import summarize
from market_data.snapshots import HOME, ROOT, SYMBOLS, capture, checksum, digest, encode
from market_data.sources import download
from market_data.view import materialize
from web.routers.m1 import render


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Файл уже существует и отличается {path.name}")
        return
    with path.open("xb") as out:
        out.write(data)


def csv_bytes(rows):
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        values = {}
        for k, value in row.items():
            if isinstance(value, (dict, list)):
                value = encode(value).decode("utf8")
            if isinstance(value, str) and value.lstrip().startswith(("=", "@", "+", "-")):
                value = "'" + value
            values[k] = value
        writer.writerow(values)
    return stream.getvalue().encode("utf-8-sig")


def table(path, rows):
    if rows:
        save(path, csv_bytes(rows))


def export(book, report, dest):
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "report.json", encode(report))
    save(dest / "index.html", render(report, offline=True).encode("utf8"))
    inventory, events = [], []
    for symbol in SYMBOLS:
        detail = book["symbols"][symbol]
        for field in ("rows", "months", "absences"):
            table(dest / f"{symbol}_{field}.csv", detail[field])
        if detail["returns"]:
            table(dest / f"{symbol}_returns.csv", [
                {**row, "verified_event_history": detail["corporate"]["verified_history"],
                 "as_of": book["at"]} for row in detail["returns"]])
        table(dest / f"{symbol}_registry.csv", detail["registry"]["periods"])
        for item in detail["events"]:
            events.append({k: item.get(k) for k in (
                "symbol", "id", "kind", "published", "received", "effective", "record", "value",
                "credit", "credit_observed", "lag", "derived_ex", "source")} | {"snapshot_at": book["observed"]})
        for tf, frame in report["symbols"][symbol]["inventory"].items():
            for name, spec in frame["fields"].items():
                inventory.append({"symbol": symbol, "tf": tf, "field": name, **spec,
                                  "snapshot_at": book["observed"], "minutes": frame["minutes"],
                                  "sources": frame["source"], "rows": frame["rows"]})
    table(dest / "fields.csv", inventory)
    table(dest / "events.csv", events)
    save(dest / "sources.json", encode(book["sources"]))
    output = {f.name: checksum(f) for f in sorted(dest.iterdir()) if f.is_file() and f.name != "checksums.json"}
    save(dest / "checksums.json", encode(output))


def build_id():
    """Изменение шаблона или кода создаёт отдельный выпуск даже при той же базе."""
    files = [*(ROOT / "market_data").glob("*.py"), ROOT / "research/m1.py", ROOT / "web/routers/m1.py",
             ROOT / "web/templates/m1.html", ROOT / "analysis/chart_history.py", ROOT / "market_sessions/calendar.py"]
    return digest({path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf8") for path in files})


def prepare(folder, *, home=HOME, publish=False):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    book = materialize(folder)
    print("Срез", folder.name, book["observed"], flush=True)
    inventory = audit(folder)
    report = summarize(book, inventory)
    report["files"] = manifest["files"]
    report["build"] = build_id()
    report["calendar_version"] = book["calendar"]
    for case in report["tests"]:
        print("OK" if case["test"] else "Проверить", case["name"], flush=True)
    key = digest(report)
    dest = home / "reports" / key
    export(book, report, dest)
    print("Отчёт", dest / "index.html", flush=True)
    if not all(case["test"] for case in report["tests"]):
        raise ValueError("Изменилась приёмочная серия. Отчёт не назначен рабочим")
    if publish:
        pointer = home / "latest"
        if pointer.exists():
            previous = pointer.read_text(encoding="ascii")
            if not re.fullmatch("[a-f0-9]{64}", previous):
                raise ValueError("Неверный идентификатор отчёта")
            old = json.loads((home / "reports" / previous / "report.json").read_bytes())
            if digest(old) != previous or old["observed"] > book["observed"]:
                raise ValueError("Нельзя подменить новую сводку более ранней")
        temp = home / ("latest-" + uuid4().hex)
        save(temp, key.encode("ascii"))
        temp.replace(pointer)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--snapshot", help="Проверить существующий снимок без сети")
    selection.add_argument("--capture", action="store_true", help="Скачать справочные поля ISS и сделать копию")
    parser.add_argument("--publish", action="store_true", help="Показать в локальном приложении")
    args = parser.parse_args()
    if args.capture:
        folder = capture(reference=download())
    else:
        if not re.fullmatch("[a-f0-9]{64}", args.snapshot):
            parser.error("Неверный код снимка")
        folder = HOME / "snapshots" / args.snapshot
    prepare(folder, publish=args.publish)


if __name__ == "__main__":
    main()
