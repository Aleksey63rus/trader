"""Связь М3 с проверенными копиями М1 и локальным журналом М2."""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
import re

from market_data.snapshots import HOME, digest, local, now, select_snapshot
from market_data.view import assess, materialize
from scenario_journal.contracts import Command
from scenario_journal.ledger import submit
from scenario_journal.workflow import Conflict

from .rules import DIRECTIONS, MODELS, START, STATES, STOCKS, VERSION, boundary, timeline


def published(home):
    key = (home / "latest").read_text(encoding="ascii")
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Некорректный указатель М1")
    report = json.loads((home / "reports" / key / "report.json").read_bytes())
    if digest(report) != key or not re.fullmatch("[0-9a-f]{64}", report["snapshot"]):
        raise ValueError("Нарушена целостность ведомости М1")
    return home / "snapshots" / report["snapshot"]


def read_book(home, day, clock):
    stamp = clock()
    if day is None:
        folder = published(home)
        book = materialize(folder, at=stamp)
    else:
        if day != date.fromisoformat(day).isoformat() or day < START or local(boundary(day)) > stamp:
            raise ValueError("Нужна закрытая дата начиная с 01.01.2026")
        at = local(boundary(day))
        folder, _, assumed = select_snapshot(home, at, reconstruct=True)
        book = materialize(folder, at=at, reconstruct=assumed)
    return book


def counts(history):
    groups = Counter(d["group"]["status"] for d in history)
    return {
        "total": len(history), "comparable": len(history) - groups["incomplete"],
        "groups": {k: groups[k] for k in ("aligned", "conflict", "inactive", "incomplete")},
        "models": {key: dict(Counter(d["models"][key]["state"] for d in history)) for key in MODELS},
    }


def comparison(book, symbol, day=None):
    item = book["symbols"][symbol]
    history = timeline(item["rows"], item["absences"], through=day)
    selected = history[-1] if history and (day is None or history[-1]["day"] == day) else None
    rows = [{k:v for k, v in row.items() if k != "snapshot_at"} for row in item["rows"]
            if row["date"] >= START and (not day or row["date"] <= day)]
    check = assess(book, symbol, since=START)
    restrictions = list(check["reasons"])
    if day and not book["reconstruction"]:
        restrictions.append("Ретроспективная проверка по уже имевшемуся снимку")
    if not selected:
        restrictions.append("Для выбранного дня нет закрытой свечи. Подстановка предыдущей цены отключена")
    elif selected["error"]:
        restrictions.append(selected["error"])
    elif selected["group"]["status"] == "incomplete":
        restrictions.append("Сравнение возможно после прогрева всех трёх моделей")
    expired = bool(selected and local(selected["valid_until"]) <= local(book["at"]))
    if expired:
        restrictions.append("Срок состояния истёк. Нужна свежая копия М1")
    # Исторический выпуск всегда остаётся реконструкцией, даже при наличии фактической копии.
    can_record = bool(selected and not selected["error"] and not expired and len(rows) <= 10000
                      and selected["group"]["ready"] == len(MODELS)
                      and (check["status"] == "usable" or
                           (day and book["reconstruction"] and len(check["reasons"]) == 1)))
    proof = digest(dict(symbol=symbol, day=day, version=VERSION, rules=MODELS, selected=selected,
                        snapshot=book["snapshot"], window=digest(rows), restrictions=restrictions))
    return dict(symbol=symbol, selected=selected, rows=len(rows), sha256=digest(rows),
                available=None if book["reconstruction"] else book["observed"],
                counts=counts(history), restrictions=restrictions, can_record=can_record,
                proof=proof, history=history)


def overview(home=HOME, *, day=None, clock=now):
    book = read_book(home, day, clock)
    context = book["symbols"]["IMOEX2"]
    reasons = [r for r in assess(book, "SBER", since=START, index=True)["reasons"] if r.startswith("IMOEX2")]
    index = {"symbol": "IMOEX2", "day": context["rows"][-1]["date"] if context["rows"] else None,
             "reasons": reasons}
    return dict(version=VERSION, rules=MODELS, labels=STATES, start=START, snapshot=book["snapshot"],
                observed=book["observed"], at=book["at"], requested=day, assumed=book["reconstruction"],
                index=index, stocks={symbol: comparison(book, symbol, day) for symbol in STOCKS})


def card(report, symbol):
    stock = report["stocks"][symbol]
    if not stock["can_record"]:
        raise Conflict("Нет полного проверенного состояния на эту дату")
    target = stock["selected"]
    signals = []
    for key, rule in MODELS.items():
        signal = target["models"][key]
        features = {**signal["features"], "дата": target["day"], "состояние": STATES[signal["state"]],
                    "начало": signal["since"], "срок исходного входа": signal["entry_expires"],
                    "закрытие": target["close"], "группа": "trend", "согласие": target["group"]["status"]}
        signals.append(dict(model=rule["name"], version=VERSION, parameters={**rule["params"], "начало": START},
                            direction=DIRECTIONS[signal["state"]], horizon="Один закрытый день D",
                            entry=rule["entry"], exit=rule["exit"],
                            cancel="Пропуск или нарушение качества. Вход не продлевается при удержании",
                            valid_until=target["valid_until"], features=features,
                            quality="Исследование без поправки на выплаты. " + signal["reason"],
                            source=f"М3 · {symbol} · {target['day']} · {stock['proof']}"))
    historical = report["requested"] is not None
    data = dict(symbol=symbol, mode="reconstruction" if historical else "current",
                at=report["at"] if historical else None, bars=stock["rows"])
    return Command(job="m3." + stock["proof"], body=dict(kind="issue", data=data, signals=signals))


def record(path, home, symbol, day, proof, *, clock=now):
    report = overview(home, day=day, clock=clock)
    stock = report["stocks"][symbol]
    if stock["proof"] != proof:
        raise Conflict("Срез или правила изменились. Обновите список наблюдения")

    def verify(data):
        series = data["series"][symbol]
        if (data["snapshot"] != report["snapshot"] or series["sha256"] != stock["sha256"]
                or series["count"] != stock["rows"] or data["last"] != stock["selected"]["day"]):
            raise Conflict("В журнал и на экран поступили разные данные. Повторите проверку М1")

    return submit(path, card(report, symbol), home=home, clock=clock, validate_input=verify)
