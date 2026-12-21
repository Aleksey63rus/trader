"""Проверяемые объявления о сессиях, без предположений о других днях."""
from __future__ import annotations

import hashlib
import json
from datetime import date, time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "data" / "calendars" / "moex-session-evidence-v4.json"
MARKETS = {"stock", "futures", "index"}


def _iso_date(value: str) -> date:
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("Неверная дата в источнике расписания")
    return result


def load_evidence(path: Path = DEFAULT_EVIDENCE) -> dict:
    """Читает версионированные доказательства. Некорректный источник не скрывается."""
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data.get("version"), str) or not data["version"]:
        raise ValueError("Не указана версия расписания")
    _iso_date(data["checked_on"])
    sources = data["sources"]
    if not isinstance(sources, dict) or not isinstance(data["entries"], list):
        raise ValueError("Некорректный источник расписания")
    for item in sources.values():
        parsed = urlparse(item["url"])
        if parsed.scheme != "https" or parsed.hostname not in {"moex.com", "www.moex.com"}:
            raise ValueError("Ссылка на источник расписания не относится к Мосбирже")
        if not item.get("title"):
            raise ValueError("Не указано название источника")
        _iso_date(item["published_on"])
    index = {}
    for entry in data["entries"]:
        if entry.get("status") not in {"open", "closed"}:
            raise ValueError("Неизвестный статус расписания")
        if not entry.get("dates") or not entry.get("markets") or not entry.get("sources"):
            raise ValueError("Неполная запись расписания")
        if not set(entry["markets"]).issubset(MARKETS) or not set(entry["sources"]).issubset(sources):
            raise ValueError("Неизвестный рынок или источник расписания")
        if entry["status"] == "open":
            if ("start" in entry) != ("end" in entry):
                raise ValueError("Неполные часы сессии")
            if "start" in entry:
                start, end = time.fromisoformat(entry["start"]), time.fromisoformat(entry["end"])
                if (start.tzinfo is not None or end.tzinfo is not None or
                        start.isoformat(timespec="minutes") != entry["start"] or
                        end.isoformat(timespec="minutes") != entry["end"] or start >= end):
                    raise ValueError("Неверные часы сессии")
        elif any(key in entry for key in ("start", "end", "trading_date")):
            raise ValueError("Часы сессии указаны для закрытого рынка")
        if entry.get("trading_date"):
            _iso_date(entry["trading_date"])
        for day in entry["dates"]:
            _iso_date(day)
            for market in entry["markets"]:
                index.setdefault((market, day), []).append(entry)
    return {"version": data["version"], "checked_on": data["checked_on"],
            "sha256": hashlib.sha256(raw).hexdigest(), "sources": sources, "index": index}


def session_for(evidence: dict, market: str, day: date) -> dict:
    if market not in MARKETS:
        raise ValueError("Неизвестный рынок")
    entries = evidence["index"].get((market, day.isoformat()), [])
    if not entries:
        return {"status": "unknown", "sources": []}
    source_ids = list(dict.fromkeys(source for item in entries for source in item["sources"]))
    sources = [{"id": key, **evidence["sources"][key]} for key in source_ids]
    # Отсутствующий торговый день дополняется известным, а не считается противоречием.
    values = [{item.get(key) for item in entries if item.get(key) is not None}
              for key in ("status", "start", "end", "trading_date")]
    if any(len(items) > 1 for items in values):
        return {"status": "conflict", "sources": sources}
    status, start, end, trading_date = [next(iter(items), None) for items in values]
    return {"status": status, "start": start, "end": end,
            "trading_date": trading_date, "sources": sources}


def compare_day(session: dict, bar_count: int, in_range: bool) -> str:
    """Не объявляет отсутствие свечи отсутствием сделок или ошибкой базы."""
    if bar_count:
        if session["status"] == "closed":
            return "review_date_mapping"
        return "bar_present"
    if not in_range:
        return "outside_observed_range"
    if session["status"] == "open":
        return "no_bar_on_scheduled_day"
    if session["status"] == "closed":
        return "no_bar_on_closed_day"
    return "no_bar_schedule_unknown"
