"""Изолированная приёмка М2 на локальных данных М1. Рабочие записи не создаёт."""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from market_data.snapshots import HOME, ROOT, checksum, encode, now
from scenario_journal import copies, ledger
from scenario_journal.contracts import Command
from scenario_journal.store import list_entries

OUTPUT = ROOT / "data" / "research" / "m2_20261227"


def seed(path, home=HOME):
    """Факты регистрации реальны. Сигналы, решения и исполнения здесь учебные."""
    if path.name != "example.sqlite" or path.exists():
        raise ValueError("Для создания примеров нужен новый файл example.sqlite")
    clock = now()
    count = 0

    def add(body, prior=None):
        nonlocal count
        count += 1
        command = Command(job=f"example:{count:04}", previous=prior["id"] if prior else None, body=body)
        record = ledger.submit(path, command, home=home)
        replay = ledger.submit(path, command, home=home)
        if record["duplicate"] or replay["id"] != record["id"] or not replay["duplicate"]:
            raise RuntimeError("Повторное задание создало дубль")
        return record

    exp = add(dict(kind="experiment", idea="Проверить восстановление карточек из журнала",
                   code="m2-example-v1", universe_on=clock.date(), symbols=["SBER", "GAZP"],
                   parameters={"свечей": 20}, cost_model="Расходы не моделируются",
                   periods=[dict(name="Проверка", start="2026-07-01", end="2026-07-31")],
                   metrics=["восстановлено"]))
    attempt = add(dict(kind="attempt", code="v1", status="failed", parameters={"свечей": 20},
                       metrics={}, note="Учебная ошибка чтения. Попытка сохранена."), exp)
    success = add(dict(kind="attempt", code="v2", status="finished", parameters={"свечей": 20},
                       metrics={"восстановлено": 1}, note="Второй пример с полным набором полей."), attempt)
    add(dict(kind="admission", verdict="research", reason="Только проверка механизма журнала."), success)

    signal = dict(model="Контроль закрытия", version="пример 1", parameters={"окно": 20},
                  direction="observe", horizon="5 закрытых дней", entry="Только при ручном подтверждении",
                  exit="По окончании наблюдения", cancel="При неполных данных",
                  valid_until=(clock + timedelta(days=7)).isoformat(), features={"тип": "дневные данные"},
                  quality="Учебная карточка", source="Пример М2, ручная запись")
    limits = dict(current_lots=0, desired_lots=1, constraints="Только проверка полей. Реальных заявок нет.",
                  final_lots=0, rubles="0", fraction="0", conflict="Условия расходятся. Оставить под наблюдением.")
    base = dict(kind="issue", experiment=exp["id"], data=dict(symbol="SBER", mode="current", bars=20),
                portfolio=limits, signals=[signal, dict(signal, model="Проверка реквизитов", direction="hold")])
    first = add(base)
    decision = add(dict(kind="decision", action="defer", comment="Дождаться уточнения условий."), first)
    updated = add(dict(kind="revision", reason="Уточнено условие отмены. Снимок не менялся.",
                       signals=[dict(signal, version="пример 2", cancel="При пропуске закрытого дня")],
                       portfolio=None), decision)
    allocation = add(dict(kind="portfolio", **{**limits, "desired_lots": 0, "conflict": "Одна версия для проверки."}), updated)
    add(dict(kind="decision", action="modify", comment="Личная пометка для проверки истории.",
             change="Вернуться к карточке через два закрытых дня."), allocation)

    check = add({**base, "data": dict(symbol="GAZP", mode="current", bars=20, index=True)})
    add(dict(kind="decision", action="reject", comment="У индекса есть неподтверждённые данные."), check)

    pre = dict(symbol="SBER", mode="reconstruction", at="2026-07-18T12:00", bars=20, adjusted=True)
    old = add({**base, "data": pre, "portfolio": None,
               "signals": [dict(signal, model="Разбор дивидендной даты", valid_until="2026-07-25T00:00")]})
    later = add(dict(kind="decision", action="unanswered", comment="На дату разбора решения не было."), old)
    add(dict(kind="outcome", rules="срок-v1", status="expired",
             prices=[{"at":"2026-07-19T00:00", "price":"249.34"}], expenses=None,
             result="Истёк срок наблюдения", reason="Ретроспективная отметка, без финансового расчёта."), later)

    fact = add({**base, "data": dict(symbol="GAZP", mode="current", bars=10),
                "signals": [dict(signal, model="Раздельный учёт", parameters={"окно": 10})],
                "portfolio": None})
    agreed = add(dict(kind="decision", action="accept", comment="Учебное решение. Сделки пока нет."), fact)
    marker = now().isoformat()
    observed = add(dict(kind="execution", reference="DEMO-001", occurred=marker, side="buy",
                        shares=10, price="100", expenses="0", comment="Вымышленная операция для проверки связей."), agreed)
    add(dict(kind="outcome", rules="наблюдение-v1", status="open",
             prices=[{"at": marker, "price":"100"}], expenses="0", result=None,
             reason="Демонстрация незавершённого наблюдения."), observed)
    add({**base, "data":dict(symbol="SBER", mode="reconstruction", at="2025-07-31T15:00", bars=10),
         "signals":[dict(signal, model="Изменение лота", valid_until="2025-08-05T15:00")], "portfolio": None})
    if ledger.audit(path)["events"] != count:
        raise RuntimeError("Неверное число событий")


def inspect(path, output):
    from web.routers.journal import render
    from web.routers.replay_journal import journal_path

    def read_all(file):
        return [ledger.history(file, x["id"]) for x in ledger.catalog(file)]

    output.mkdir(parents=True, exist_ok=True)
    status = ledger.audit(path)
    records = read_all(path)
    backup = copies.backup(path)
    with TemporaryDirectory(dir=output) as tmp:
        restored = Path(tmp) / "recovered.sqlite"
        copies.restore(path, backup["file"], restored)
        if ledger.audit(restored) != status or read_all(restored) != records:
            raise RuntimeError("Не совпали карточки после восстановления")
    legacy = journal_path()
    old_counts = {}
    if legacy.is_file():
        before = checksum(legacy)
        old_counts = {s: len(list_entries(legacy, s, -1)) for s in ("SBER", "GAZP", "IMOEX2")}
        if checksum(legacy) != before:
            raise RuntimeError("Предыдущий архив изменился при чтении")
    result = {**status, "backup": backup, "recovered": True, "archive_counts": old_counts}
    (output / "verification.json").write_bytes(encode(result))
    (output / "index.html").write_text(render({"records": records, "verification": result}), encoding="utf8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=ledger.DEFAULT_HOME)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    path = args.home / "example.sqlite"
    if not path.exists():
        seed(path)
    inspect(path, args.output)


if __name__ == "__main__":
    main()
