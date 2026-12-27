"""Справочник и события. Даты действия, публикации и получения не взаимозаменяемы."""
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import groupby

from .snapshots import SYMBOLS, local

REGISTRY = {"lot", "tick", "rename", "suspension", "resume", "delist", "listing", "sector", "issuer", "board"}
KINDS = REGISTRY | {"dividend", "split"}


def positive(value):
    try:
        x = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Не числовое значение") from exc
    if not x.is_finite() or x <= 0:
        raise ValueError("Ожидается положительное конечное значение")
    return x


def validate(item):
    kind = item["kind"]
    if (kind not in KINDS or item["symbol"] not in SYMBOLS or not item["source"] or not item["id"]):
        raise ValueError("Неидентифицированное событие")
    day = date.fromisoformat(item["effective"])
    if kind in {"dividend", "split", "tick", "lot"}:
        if item["symbol"] == "IMOEX2":
            raise ValueError("К индексу нельзя применять события бумаг")
        value = positive(item["value"])
        if kind == "lot" and value != int(value):
            raise ValueError("Дробное число бумаг в лоте")
    if kind == "dividend":
        record = date.fromisoformat(item["record"])
        if record < day or (item.get("credit") and date.fromisoformat(item["credit"]) < record):
            raise ValueError("Некорректный порядок дат дивиденда")
    if kind in ("rename", "issuer", "sector", "board") and not item.get("value"):
        raise ValueError("Пустой реквизит")


def visible_events(events, symbol, at, *, observed=None, reconstruct=False):
    """Внутри каждого источника берём последнюю известную редакцию одного события."""
    at = local(at)
    if symbol not in SYMBOLS:
        raise ValueError("Инструмент вне М1")
    known = {}
    for row in events:
        if row["symbol"] != symbol:
            continue
        published = local(row["published"])
        # При реконструкции заменяем только неизвестное время получения.
        # Если редакция фактически получена позднее, использовать её нельзя.
        received = row.get("received") or (None if reconstruct else observed)
        if (published > at or (received and local(received) > at)
                or (not reconstruct and not received)):
            continue
        validate(row)
        key = row["id"]
        version = (published, local(received) if received else published)
        if key in known and version == known[key][0] and row != known[key][1]:
            raise ValueError("Конфликт редакций события")
        if key not in known or version > known[key][0]:
            known[key] = version, row
    result = []
    for _, row in known.values():
        if not row.get("cancelled"):
            row = dict(row)
            # Последующая отметка о зачислении имеет собственное время получения.
            if row["kind"] == "dividend":
                stamp = row.get("credit_observed")
                if not stamp or local(stamp) > at or (row.get("credit") or "") > at.date().isoformat():
                    row["credit"] = None
                    row.pop("credit_observed", None)
            result.append(row)
    return sorted(result, key=lambda r: (r["effective"], r["id"]))


def registry(card, facts, events, at):
    """Периоды полуоткрытые. Значения ISS действуют только с момента их наблюдения."""
    at = local(at)
    day = at.date().isoformat()
    selected = [e for e in events if e["kind"] in REGISTRY and e["symbol"] == card["symbol"]]
    if local(card["observed"]) <= at:
        change = local(card["observed"]).date().isoformat()
        fields = dict(card, **facts)
        fields["state"] = ("index" if card["symbol"] == "IMOEX2" else
                           "active" if card["status"] == "A" else "unknown")
        selected.append({"effective": change, "kind": "card", "id": "ISS", "source": "ISS",
                         "published": card["observed"], "fields": fields})
    selected.sort(key=lambda e: (e["effective"], e["published"], e["id"]))
    periods = []
    state = {"symbol": card["symbol"], "id": card["id"], "exchange": "MOEX",
             "state": "unknown", "lot": None, "tick": None, "board": None}
    for start, group in groupby(selected, key=lambda e: e["effective"]):
        changes = list(group)
        if periods:
            periods[-1]["until"] = start
        for event in changes:
            kind = event["kind"]
            if kind == "card":
                state.update(event["fields"])
                state["id"] = card["id"]
            elif kind in ("suspension", "resume", "delist", "listing"):
                state["state"] = {"suspension": "suspended", "resume": "active",
                                  "listing": "active", "delist": "delisted"}[kind]
            else:
                field = "symbol" if kind == "rename" else kind
                state[field] = event["value"]
        periods.append({"from": start, "until": None, "fields": dict(state),
                        "changes": [x["id"] for x in changes]})
    current = next((p for p in reversed(periods) if p["from"] <= day), None)
    return {"periods": periods, "current": current, "identity": card["id"]}


def _actions(events):
    """Для одной бумаги нужны уже отобранные версии, по одной на событие."""
    seen = set()
    symbol = None
    for event in events:
        if event["kind"] not in ("dividend", "split") or event.get("cancelled"):
            continue
        validate(event)
        if symbol and symbol != event["symbol"]:
            raise ValueError("События разных бумаг")
        symbol = event["symbol"]
        if event["id"] in seen:
            raise ValueError("Повтор события")
        seen.add(event["id"])
        yield event


def adjustments(rows, events):
    """Изменения цены и валовая доходность на одну исходную акцию, без реинвестирования.
    Дивиденд на ex-дате — экономическая поправка. Она не проводит деньги по счёту.
    """
    actions = {}
    for event in _actions(events):
        actions.setdefault(event["effective"], []).append(event)
    previous, output = None, []
    for bar in rows:
        day = bar["date"]
        if previous and previous["date"] >= day:
            raise ValueError("Даты ряда должны строго возрастать")
        ex = actions.get(day, [])
        factor, dividend = Decimal(1), Decimal(0)
        for item in ex:
            if item["kind"] == "split":
                factor *= positive(item["value"])
            else:
                dividend += positive(item["value"])
        item = {"date": day, "raw_close": bar["close"], "price_return": None, "adjusted_return": None,
                "cash_adjustment": str(dividend), "split_factor": str(factor),
                "events": [event["id"] for event in ex], "reason": None}
        if previous is None:
            item["reason"] = "first"
        elif not bar["valid"] or not previous["valid"]:
            item["reason"] = "prices"
        elif bar.get("gap_before") or any(previous["date"] < ex_day < day for ex_day in actions):
            item["reason"] = "gap"
        else:
            close, before = positive(bar["close"]), positive(previous["close"])
            item["price_return"] = float(close / before - 1)
            if factor != 1 and dividend:
                item["reason"] = "ambiguous_basis"
            else:
                item["adjusted_return"] = float((close * factor + dividend) / before - 1)
        previous = bar
        output.append(item)
    return output


def entitlement(events, day, *, shares, levels, rights):
    """Состояние с фиксированного начального остатка. Право задаётся в штуках на дату реестра.

    Пересчёт всегда с исходных уровней. Сумма к получению переносится в деньги
    только при фактическом подтверждении. Право не выводится из текущего остатка.
    """
    quantity = Decimal(str(shares))
    prices = [positive(x) for x in levels]
    due = paid = Decimal(0)
    cutoff = date.fromisoformat(day)
    for e in sorted(_actions(events), key=lambda x: x["effective"]):
        if (e["effective"] > day or local(e["published"]).date() > cutoff
                or (e.get("received") and local(e["received"]).date() > cutoff)):
            continue
        if e["kind"] == "split":
            ratio = positive(e["value"])
            quantity *= ratio
            prices = [x / ratio for x in prices]
        elif e["record"] <= day and e["id"] in rights:
            amount = positive(e["value"]) * positive(rights[e["id"]])
            if (e.get("credit") and e["credit"] <= day and e.get("credit_observed")
                    and local(e["credit_observed"]).date() <= cutoff):
                paid += amount
            else:
                due += amount
    return {"shares": quantity, "levels": prices, "receivable": due, "cash": paid, "total": due + paid}
