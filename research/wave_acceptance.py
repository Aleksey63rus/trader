"""Проверка целостности, повторяемости семи интервалов и журнала."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from analysis.wavebook.ledger import DEFAULT_PATH, get, record
from analysis.wavebook.logic import FRAMES, digest
from research.stage3_review import SYMBOLS, preserve
from web.routers.wavebook import render
from web.wave_book import REVISION, collect

DAYS = ("2026-07-27", "2026-12-25", None)


def inspect(book):
    if set(book["layers"]) != set(FRAMES) or len(book["relations"]) != 6:
        raise ValueError("Нарушена последовательность интервалов")
    result = Counter()
    for layer in book["layers"].values():
        if layer["bars"] == 0 or not layer["models"] or not layer["search"]["status"]:
            raise ValueError("Для приёмки требуются заполненные ряды")
        ids = {m["id"] for m in layer["models"] if not m["complete"]}
        result.update(models=len(layer["models"]), other=len(layer["alternatives"]),
                      paths=len(layer["paths"]), reserve=len(layer["reserve"]),
                      bars=layer["bars"], short=layer["short"])
        for m in layer["models"] + layer["alternatives"]:
            if m["verdict"] == "fail" or any(p["available"] > layer["closed"] for p in m["points"]):
                raise ValueError("Нарушены правила или дата формирования")
            result.update(verified=int(m["proven"]))
        events = set()
        for item in layer["paths"]:
            event = item["event"]
            if (event in events or not set(item["models"]) <= ids or not item["cancel"]
                    or not item["target"] or not item["rule"] or not item["condition"]):
                raise ValueError("Повторный выпуск или неверные условия")
            events.add(event)
    for relation in book["relations"]:
        for leg in relation["legs"]:
            checks = leg["probes"]
            if not checks or checks[0]["tf"] != relation["lower"]:
                raise ValueError("Пропущена проверка соседнего интервала")
            if any(check["status"] not in {"PASS", "FAIL", "UNKNOWN"} for check in checks):
                raise ValueError("Неизвестный результат проверки звена")
            result.update(probes=len(checks), withAnchors=int(any(p["size"] for p in checks)),
                          support=int(any(p["status"] == "PASS" for p in checks)),
                          conflicts=int(any(p["status"] == "FAIL" for p in checks)))
        result.update(links=len(relation["pairs"]), legs=len(relation["legs"]),
                      matched=sum(bool(q["matches"]) for q in relation["legs"]))
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capture", action="store_true", help="Записать реальные срезы в отдельный рабочий журнал волн")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    root = args.dest / (REVISION[:16] + ("-live" if args.capture else ""))
    root.mkdir(exist_ok=True, parents=True)
    path = DEFAULT_PATH if args.capture else root / "observations.sqlite"
    if not args.render_only:
        receipt = {}
        for symbol in SYMBOLS:
            for day in DAYS:
                key = symbol + "_" + (day or "map")
                start = perf_counter()
                book, frames = collect(symbol, day)
                result = inspect(book)
                entry = record(path, book, frames)
                saved = get(path, symbol, entry["seq"])
                if saved != entry:
                    raise ValueError("Запись изменилась")
                receipt[key] = {"fingerprint": book["fingerprint"], "seq": saved["seq"],
                                "summary": result, "saved": digest(saved)}
                print(key, round(perf_counter()-start, 2), result, flush=True)
                del book, frames
        # Второй проход после всех трёх инструментов и запись прошлых дат без доступа к будущим записям.
        for symbol in SYMBOLS:
            for day in DAYS:
                key = symbol + "_" + (day or "map")
                expected = receipt[key]
                again, frames = collect(symbol, day)
                saved = record(path, again, frames)
                if (again["fingerprint"] != expected["fingerprint"] or inspect(again) != expected["summary"]
                        or digest(saved) != expected["saved"]):
                    raise ValueError(f"Изменён расчёт или выпуск {key}")
                print("repeat", key, expected["fingerprint"][:12], flush=True)
        preserve(root / "receipts.json", receipt)
        print("SHA-256", digest(receipt), flush=True)
    if args.data_only:
        return
    receipt = json.loads((root / "receipts.json").read_bytes())
    books = []
    for symbol in SYMBOLS:
        for day in reversed(DAYS):
            expected = receipt[symbol + "_" + (day or "map")]
            book = get(path, symbol, expected["seq"])
            if digest(book) != expected["saved"] or book["revision"] != REVISION:
                raise ValueError("Ошибка версии журнала")
            books.append(book)
    (args.dest / "index.html").write_text(render(SYMBOLS[0], books), encoding="utf-8")


if __name__ == "__main__":
    main()
