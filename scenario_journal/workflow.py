"""Сборка карточки из М1 и проверка связей при добавлении событий."""
from __future__ import annotations

import json

from market_data.snapshots import digest, local, select_snapshot
from market_data.view import assess, materialize
from .contracts import Source


class Conflict(ValueError):
    """Команда не соответствует открытой версии карточки."""


def snapshot(home, spec: Source, clock):
    at = local(spec.at) if spec.at else clock
    if at > clock:
        raise ValueError("Срез в будущем недоступен")
    historical = spec.mode == "reconstruction"
    folder, manifest, assumed = select_snapshot(home, at, reconstruct=historical)
    book = materialize(folder, at=at, reconstruct=assumed)
    equity = book["symbols"][spec.symbol]
    tail = equity["rows"][-spec.bars:]
    if not tail:
        raise ValueError("На эту дату нет закрытых дневных данных")
    first = tail[0]["date"]
    checks = assess(book, spec.symbol, since=first, index=spec.index, terms=spec.terms,
                    adjusted=spec.adjusted, liquidity=spec.liquidity)
    if len(tail) < spec.bars:
        checks["reasons"].append("Недостаточно закрытых свечей для заданного окна")
    if historical and not assumed:
        checks["reasons"].append("Исторический разбор уже зафиксированной копии")
    if checks["reasons"]:
        checks["status"] = "observe"

    # Храним точные строки предоставленного стратегии окна, а не только имя файла.
    # Метка копии хранится отдельно, чтобы повторное копирование не меняло отпечаток цен.
    series = {}
    for symbol in [spec.symbol] + (["IMOEX2"] if spec.index else []):
        item = book["symbols"][symbol]
        rows = [{k: v for k, v in bar.items() if k != "snapshot_at"}
                for bar in item["rows"] if bar["date"] >= first]
        series[symbol] = {"board": "SNDX" if symbol == "IMOEX2" else "TQBR",
                          "rows": rows, "count": len(rows), "sha256": digest(rows)}
    inputs = {"series": series}
    if spec.adjusted:
        inputs["returns"] = [r for r in equity["returns"] if r["date"] >= first]
    facts = json.loads((folder / "events.json").read_bytes())
    return {
        "symbol": spec.symbol, "exchange": "MOEX", "board": "TQBR", "interval": "D",
        "identity": equity["registry"]["identity"], "request": spec.model_dump(mode="json"),
        "as_of": book["at"], "cutoff": book["cutoff"], "last": tail[-1]["date"],
        "close": tail[-1]["close"], "closed_at": tail[-1]["closed_at"],
        "observed": book["observed"], "available_at": None if assumed else book["observed"],
        "assumed": assumed, "snapshot": folder.name, "version": book["version"],
        "calendar": book["calendar"], "calendar_hash": manifest["files"]["calendar.json"],
        "events_version": facts.get("version", manifest["files"]["events.json"]),
        "events_hash": manifest["files"]["events.json"], "iss_hash": manifest["files"]["iss.json"],
        "events": equity["events"], "registry": equity["registry"]["current"],
        "checks": checks, "fingerprint": digest(inputs), **inputs,
    }


def last(rows, *kinds):
    return next((row for row in reversed(rows) if row["kind"] in kinds), None)


def portfolio(payload, signals):
    if not payload:
        return None
    return {**payload, "signals": [signal["id"] for signal in signals]}


def card(payload, data, event_id, base):
    signals = []
    for i, item in enumerate(payload["signals"]):
        if local(item["valid_until"]) <= base:
            raise ValueError("Срок сигнала должен быть позже момента выпуска")
        signals.append({**item, "id": f"{event_id}.{i + 1}", "snapshot": data["fingerprint"]})
    return {**payload, "signals": signals, "portfolio": portfolio(payload["portfolio"], signals)}


def next_event(body, rows, data, event_id, when):
    """Валидация выполняется под блокировкой записи. Время задаётся сервером."""
    payload = body.model_dump(mode="json", exclude={"kind"})
    kind = body.kind
    if kind == "experiment":
        if body.universe_on > when.date():
            raise ValueError("Состав бумаг на будущую дату неизвестен")
        return "research", payload
    if kind == "issue":
        historical = body.data.mode == "reconstruction"
        payload["data"] = data
        origin = "reconstruction" if historical else "current"
        return origin, card(payload, data, event_id, local(data["as_of"]) if historical else when)

    root = rows[0]
    if root["kind"] == "experiment":
        if kind not in {"attempt", "admission"}:
            raise Conflict("Для эксперимента можно добавить попытку или решение о допуске")
        attempts = [r for r in rows if r["kind"] == "attempt"]
        if kind == "attempt":
            expected = set(root["body"]["metrics"])
            if body.status == "finished" and (expected - body.metrics.keys()
                                               or any(body.metrics[k] is None for k in expected)):
                raise ValueError("Для успешной попытки нужны все объявленные метрики")
            payload["number"] = len(attempts) + 1
        else:
            if body.verdict == "admitted" and not any(r["body"]["status"] == "finished" for r in attempts):
                raise Conflict("Для допуска нужна завершённая попытка")
            payload["attempts"] = [row["id"] for row in attempts]
        return "research" if kind == "attempt" else "user", payload

    if kind in {"attempt", "admission"}:
        raise Conflict("Выбрана карточка сигнала, а не эксперимент")
    release = last(rows, "issue", "revision")
    source = root["body"]["data"]
    start = local(source["as_of"]) if root["origin"] == "reconstruction" else local(root["saved_at"])
    current = rows[rows.index(release):]
    signals = release["body"]["signals"]
    payload["release"] = release["id"]
    if kind == "revision":
        return "user", card(payload, source, event_id, start if root["origin"] == "reconstruction" else when)
    if kind == "portfolio":
        payload = portfolio(payload, signals)
    if kind == "decision":
        allocation = last(current, "portfolio")
        payload["portfolio"] = allocation["id"] if allocation else (
            release["id"] if release["body"].get("portfolio") else None)
    if kind == "execution":
        if root["origin"] == "reconstruction":
            raise Conflict("В реконструкции нельзя фиксировать фактическое исполнение")
        if body.price <= 0 or not start <= local(body.occurred) <= when:
            raise ValueError("Проверьте цену и время состоявшегося исполнения")
        matching = [r for r in rows if r["kind"] == kind and r["body"]["reference"] == body.reference]
        if body.corrects != (matching[-1]["id"] if matching else None):
            raise Conflict("Повтор исполнения или неверная ссылка на исправление")
        if matching:
            payload["release"] = matching[-1]["body"]["release"]
            payload["decision"] = matching[-1]["body"]["decision"]
        else:
            if local(body.occurred) < local(release["saved_at"]):
                raise ValueError("Исполнение предшествует выбранной версии")
            decision = last([r for r in current if local(r["saved_at"]) <= local(body.occurred)],
                            "decision", "portfolio")
            payload["decision"] = decision["id"] if decision and decision["kind"] == "decision" else None
    if kind == "outcome":
        baseline = start if root["origin"] == "reconstruction" else local(release["saved_at"])
        if any(not baseline <= local(point.at) <= when for point in body.prices):
            raise ValueError("Цена вне периода наблюдения")
        if body.status == "expired" and max(local(s["valid_until"]) for s in signals) > when:
            raise ValueError("Срок действия ещё не истёк")
        payload["unfinished"] = body.status == "open"
    previous = last(current, kind)
    if kind in {"decision", "outcome", "portfolio"}:
        payload["supersedes"] = previous["id"] if previous else None
    return "user", payload


def summary(rows):
    root, head = rows[0], rows[-1]
    result = {"id": root["id"], "kind": root["kind"], "origin": root["origin"],
              "head": head["id"], "created": root["saved_at"], "updated": head["saved_at"],
              "count": len(rows), "seq": head["seq"]}
    if root["kind"] == "experiment":
        status = last(rows, "attempt", "admission")
        return {**result, "title": root["body"]["idea"], "symbols": root["body"]["symbols"],
                "attempts": sum(r["kind"] == "attempt" for r in rows),
                "admission": status["body"].get("verdict", "pending") if status else "pending"}
    release = last(rows, "issue", "revision")
    current = rows[rows.index(release):]
    decision, outcome = last(current, "decision", "portfolio"), last(current, "outcome")
    data = root["body"]["data"]
    return {**result, "title": " · ".join(s["model"] for s in release["body"]["signals"]),
            "symbol": data["symbol"], "date": data["last"], "as_of": data["as_of"],
            "quality": data["checks"]["status"], "release": release["id"],
            "decision": decision["body"].get("action", "unanswered") if decision else "unanswered",
            "outcome": outcome["body"]["status"] if outcome else "open",
            "executions": sum(r["kind"] == "execution" and not r["body"].get("corrects") for r in rows),
            "revision": 1 + sum(r["kind"] == "revision" for r in rows)}
