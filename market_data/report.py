"""Данные для приёмки М1 и проверок на дату. Сигналы здесь не формируются."""
from __future__ import annotations

from .events import adjustments, entitlement, visible_events
from .snapshots import SYMBOLS
from .view import assess


def compact(book, symbol):
    data = book["symbols"][symbol]
    daily = data["rows"]
    return {"symbol": symbol, "at": book["at"], "observed": book["observed"],
            "reconstruction": book["reconstruction"], "snapshot": book["snapshot"],
            "bars": len(daily), "last": daily[-1] if daily else None,
            "month": data["months"][-1] if data["months"] else None,
            "current": data["registry"]["current"], "dividends": data["corporate"]["events"],
            "independent": assess(book, symbol, since="2026-01-01") if symbol != "IMOEX2" else None,
            "dependent": assess(book, symbol, index=True, since="2026-01-01") if symbol != "IMOEX2" else None}


def cases(book):
    """Контрольные примеры зафиксированы для приёмки от 27.12.2026."""
    sber = book["symbols"]["SBER"]
    index = book["symbols"]["IMOEX2"]
    days = {b["date"]: b for b in sber["rows"]}
    weekend = days.get("2026-12-26", {})
    share = next((x for x in sber["returns"] if x["date"] == "2026-07-18"), None)
    confirmed = (share and share["cash_adjustment"] == "37.64"
                 and days[share["date"]]["trade_day"] == "2026-07-20"
                 and share["price_return"] is not None and share["adjusted_return"] is not None)
    gap = next((x for x in index["absences"] if x["date"] == "2026-05-01"), {})
    filled = any(x["date"] == "2026-05-01" for x in index["rows"])
    if filled:
        # После исправления у поставщика сохраняем проверку на учебном пропуске.
        sample_index = {**index, "rows": [x for x in index["rows"] if x["date"] != "2026-05-01"],
                        "absences": [{"date": "2026-05-01", "reason": "missing"}]}
        check = assess({**book, "symbols": {"SBER": sber, "IMOEX2": sample_index}}, "SBER", index=True)
        blocked = any(reason.startswith("IMOEX2 · пропуск") for reason in check["reasons"])
    periods = sber["registry"]["periods"]
    def lot(day):
        return next((p["fields"]["lot"] for p in periods if p["from"] <= day < (p["until"] or "9999-12-31")), None)
    split = dict(id="sample", symbol="SBER", kind="split", effective="2026-02-10",
                 source="fixture", value=10, published="2026-02-01")
    sample = entitlement([split], "2026-02-10", shares=3, levels=[100, 90], rights={})
    result = adjustments([dict(date="2026-02-09", close=100, valid=True),
                          dict(date="2026-02-10", close=10, valid=True)], [split])
    base = dict(id="late", symbol="SBER", kind="dividend", published="2026-02-01", effective="2026-02-10",
                source="fixture", value="8", record="2026-02-11", received="2026-02-01")
    revised = dict(base, value="9", received="2026-02-03")
    def value(at):
        return visible_events([base, revised], "SBER", at)[0]["value"]
    return [
        {"name": "Выходная сессия", "mode": "SBER · ISS",
         "test": weekend.get("sessions") == ["5"] and weekend["trade_day"] == "2026-12-28"
                 and weekend["closed_at"] == "2026-12-27T00:00:00",
         "detail": "Суббота 26.12.2026 осталась отдельной свечой. В расчёт она входит с 00:00 27 декабря. "
                   "Торговый день по ISS — 28 декабря."},
        {"name": "Дивидендный разрыв", "mode": "SBER · реконструкция",
         "test": bool(confirmed and share["price_return"] < 0 < share["adjusted_return"]),
         "detail": (f"18.07.2026 цена закрытия изменилась на {share['price_return']:.2%}. "
                   f"С поправкой 37,64 ₽ на акцию изменение составило {share['adjusted_return']:.2%}. "
                   "Дата реестра — 20 июля. Зачисление денег не подтверждено."
                   if confirmed else "Проверьте цены и привязку торгового дня 18.07.2026.")},
        {"name": "Дробление 1 к 10", "mode": "Учебный пример",
         "test": sample["shares"] == 30 and sample["levels"] == [10, 9] and result[-1]["adjusted_return"] == 0,
         "detail": "3 акции по 100 ₽ превращаются в 30 по 10 ₽. Уровень 90 ₽ превращается в 9 ₽. "
                   "Стоимость остаётся 300 ₽. Корпоративное событие в исходные данные не внесено."},
        {"name": "Смена лота", "mode": "SBER · сообщение биржи",
         "test": lot("2025-07-31") == 10 and lot("2025-08-01") == 1,
         "detail": "31.07.2025 в лоте 10 акций, 01.08.2025 — одна. Меняется единица заявки. "
                   "Количество уже имеющихся бумаг и цены не пересчитываются."},
        {"name": "Пропуск свечи", "mode": "Учебный пример" if filled else "IMOEX2 · ISS",
         "test": blocked if filled else gap.get("reason") == "missing" and gap.get("trade_day") == "2026-05-04",
         "detail": ("В этом снимке свеча за 01.05.2026 есть. При её исключении из тестовой выборки "
                    "индексный фильтр остановлен." if filled else
                    "01.05.2026 в итогах сессии 5 есть запись за торговый день 4 мая. "
                    "Дневная свеча в копии отсутствует. Значение не подставлено.")},
        {"name": "Позднее исправление", "mode": "Учебный пример",
         "test": value("2026-02-02") == "8" and value("2026-02-03") == "9" and value("2026-02-02") == "8",
         "detail": "На 2 февраля известна сумма 8 ₽. После получения исправления 3 февраля — 9 ₽. "
                   "При возврате ко 2 февраля сохраняется первоначальная сумма."}
    ]


def summarize(book, audit):
    if audit["snapshot"] != book["snapshot"] or audit["observed"] != book["observed"]:
        raise ValueError("Инвентаризация относится к другой копии")
    stats = {}
    for symbol in SYMBOLS:
        data = book["symbols"][symbol]
        daily = data["rows"]
        if not daily:
            raise ValueError(f"Отсутствуют дневные свечи {symbol}")
        short = compact(book, symbol)
        short.update(first=daily[0]["date"], counts=data["counts"], registry=data["registry"],
                     last_month=data["months"][-1]["date"] if data["months"] else None,
                     month_count=len(data["months"]), inventory=audit["inventory"][symbol]["frames"],
                     absent=audit["inventory"][symbol]["absent"], events=data["events"], quality=data["corporate"],
                     anomalies=[{"date": x["date"], "reason": reason} for x in daily for reason, test in (
                         ("OHLC", not x["valid"]), ("Восстановлена из часов", (x["source"] or "").startswith("built")),
                         ("Неизвестен источник", not x["source"]),
                         ("Нет объёма сделок", symbol != "IMOEX2" and x["volume"] == 0),
                         ("Противоречие расписанию", x["conflict"])) if test],
                     gaps=[q for q in data["absences"] if q["reason"] in ("missing", "market_only")],
                     exceptions={q["date"]: q["reason"] for q in data["absences"]
                                 if q["reason"] in ("closed", "no_quotes")},
                     corrections=[q for q in data["returns"] if q["events"]],
                     calendar=[[x["date"], x["trade_day"], x["sessions"], x["closed_at"], x["planned"],
                                x["start"], x["end"], x["valid"]] for x in daily])
        if symbol != "IMOEX2":
            short["terms"] = assess(book, symbol, terms=True, liquidity=True, since="2026-01-01")
            short["adjusted"] = assess(book, symbol, adjusted=True, since="2026-01-01")
        stats[symbol] = short
    return {"snapshot": book["snapshot"], "at": book["at"], "observed": book["observed"],
            "version": book["version"], "sources": book["sources"], "reference_as_of": book["reference_as_of"],
            "symbols": stats, "tests": cases(book),
            "total": sum(f["rows"] for s in stats.values() for f in s["inventory"].values())}
