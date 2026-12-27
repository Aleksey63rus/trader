"""Воспроизведение М1. Все даты интерпретируются в Москве."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
import json
from math import isfinite

import pandas as pd

from analysis.chart_history import monthly_from_daily, display_turnover
from market_sessions.calendar import load_evidence, session_for

from .events import adjustments, registry, visible_events
from .snapshots import SYMBOLS, local, metadata, readonly, verify, select_snapshot


def reconcile(symbol, day, security, calendar, at):
    """Фактические сессии инструмента и объявленное расписание рынка ведутся отдельно."""
    day_id = day.isoformat()
    planned = session_for(calendar, "index" if symbol == "IMOEX2" else "stock", day)
    refs = planned.get("sources", [])
    if any(s["published_on"] >= at.date().isoformat() for s in refs):
        planned, refs = {"status": "unknown"}, []
    rows, empty = [], []
    for code, dates in security["sessions"].items():
        if day_id not in dates:
            continue
        if day_id in security["no_quotes"].get(code, ()):
            empty.append(code)
        else:
            rows.append((code, dates[day_id]))
    dates = {t for _, t in rows if t}
    if planned.get("trading_date"):
        dates.add(planned["trading_date"])
    conflict = len(dates) > 1 or (bool(rows) and planned["status"] == "closed") or planned["status"] == "conflict"
    return {"date": day_id, "weekend": day.weekday() >= 5, "planned": planned["status"],
            "start": planned.get("start"), "end": planned.get("end"),
            "references": [s["id"] for s in refs], "sessions": [k for k, _ in rows],
            "empty_sessions": empty, "trade_day": next(iter(dates)) if len(dates) == 1 else None,
            "conflict": conflict}


def numeric(x):
    return isinstance(x, (int, float)) and isfinite(x)


def daily_data(conn, symbol, cutoff, requested, observed, security, calendar):
    metadata(conn, symbol)
    # В D метка 00:00 обозначает весь календарный день. Не берём цену незакрытого дня.
    cursor = conn.execute("""SELECT ts,open,high,low,close,volume,value,source FROM candles
                        WHERE timeframe='D' AND ts<? ORDER BY ts""", (cutoff.date().isoformat(),))
    raw = {}
    duplicates = set()
    for ts, op, hi, lo, cl, volume, value, source in cursor:
        stamp = local(ts)
        if stamp != datetime.combine(stamp.date(), datetime.min.time()):
            raise ValueError("Дневная метка не на границе дня")
        day = stamp.date().isoformat()
        if day in raw:
            duplicates.add(day)
        good = (all(numeric(x) and x > 0 for x in (op, hi, lo, cl))
                and lo <= min(op, cl) and hi >= max(op, cl))
        raw[day] = dict(open=op, high=hi, low=lo, close=cl, volume=volume, value=value,
                        source=source, valid=good, closed_at=(stamp+timedelta(days=1)).isoformat(),
                        snapshot_at=observed.isoformat())
    if not raw:
        return [], [], {"empty": 1}
    date0 = date.fromisoformat(min(raw))
    for sess in security["sessions"].values():
        if sess:
            date0 = min(date0, date.fromisoformat(min(sess)))
    rows, exceptions = [], []
    counts = Counter()
    gap = False
    for i in range((requested.date() - date0).days):
        day = date0 + timedelta(days=i)
        key = day.isoformat()
        detail = reconcile(symbol, day, security, calendar, requested)
        bar = raw.get(key)
        counts["known_calendar" if detail["planned"] != "unknown" else "unknown_calendar"] += 1
        if not bar:
            if detail["sessions"]:
                tag = "missing"
            elif detail["empty_sessions"]:
                tag = "no_quotes"
            elif detail["planned"] == "open":
                tag = "market_only"
            elif detail["planned"] == "closed":
                tag = "closed"
            else:
                tag = "unverified"
            counts[tag] += 1
            if tag in ("missing", "market_only"):
                gap = True
            exceptions.append({**detail, "reason": tag})
            continue
        if key in duplicates:
            bar["valid"] = False
            counts["duplicates"] += 1
        if detail["conflict"]:
            counts["conflicts"] += 1
        if not bar["valid"]:
            counts["bad_prices"] += 1
        if not numeric(bar["volume"]) or bar["volume"] < 0:
            counts["bad_volume"] += 1
        if not numeric(bar["value"]) or bar["value"] < 0:
            counts["bad_value"] += 1
        if bar["volume"] == 0:
            counts["zero_volume"] += 1
        if not bar["source"] or bar["source"].startswith("built"):
            counts["derived"] += 1
        counts["matched" if detail["sessions"] else "no_issue_history"] += 1
        counts["weekend"] += int(detail["weekend"])
        rows.append({**detail, **bar, "gap_before": gap})
        gap = False
    return rows, exceptions, dict(counts)


def closed_months(rows, cutoff, absences=()):
    frame = pd.DataFrame(rows).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    monthly = monthly_from_daily(frame, cutoff=pd.Timestamp(cutoff))
    turnover = display_turnover(monthly, "M", frame)
    gaps = Counter(x["date"][:7] for x in absences if x["reason"] in ("missing", "market_only"))
    return [{"date": str(t.date()), "closed_at": (t + pd.Timedelta(days=1)).isoformat(),
             "open": q.open, "high": q.high, "low": q.low, "close": q.close, "volume": q.volume,
             "value": None if pd.isna(turnover[t]) else float(turnover[t]),
             "missing_days": gaps[str(t.date())[:7]],
             "bad_source_bars": int(q.bad_source_bars)} for t, q in monthly.iterrows()]


def materialize(folder, *, at=None, reconstruct=False):
    info = verify(folder)
    observed = local(info["observed"])
    at = local(at or observed)
    if observed > at and not reconstruct:
        raise LookupError("К этому моменту снимок ещё не существовал")
    assumed = observed > at
    limit = min(at, local(info["started"]))
    references = json.loads((folder / "iss.json").read_bytes())
    facts = json.loads((folder / "events.json").read_bytes())
    calendar = load_evidence(folder / "calendar.json")
    book = {"version": info["version"], "snapshot": folder.name, "at": at.isoformat(),
            "observed": info["observed"], "cutoff": limit.isoformat(), "reconstruction": assumed,
            "reference_as_of": references["observed"], "sources": facts["sources"],
            "calendar": calendar["version"], "symbols": {}}
    for symbol in SYMBOLS:
        sec = references["symbols"][symbol]
        if sec["symbol"] != symbol:
            raise ValueError("Чужая запись ISS")
        card = {k: v for k, v in sec.items() if k not in ("sessions", "no_quotes", "limits", "dividends_block")}
        events = visible_events(facts["events"], symbol, at, observed=observed, reconstruct=assumed)
        register = registry(card, facts["instruments"][symbol], events, at)
        with closing(readonly(folder / (symbol + ".sqlite"))) as conn:
            rows, exceptions, counts = daily_data(conn, symbol, limit, at, observed, sec, calendar)
        cash = [e for e in events if e["kind"] == "dividend"]
        months = closed_months(rows, limit, exceptions) if rows else []
        last = date.fromisoformat(rows[-1]["date"]) if rows else None
        book["symbols"][symbol] = {"registry": register, "rows": rows, "absences": exceptions,
            "counts": counts, "months": months, "events": events, "limits": sec["limits"],
            "returns": adjustments(rows, events) if symbol != "IMOEX2" else [],
            "stale_days": (at.date() - last).days - 1 if last else None,
            "corporate": {"verified_history": False, "events": len(cash),
                          "iss_rows": sec.get("dividends_block") if not assumed else None}}
    return book


def view_at(home, at, *, reconstruct=False):
    folder, _, assumed = select_snapshot(home, at, reconstruct=reconstruct)
    return materialize(folder, at=at, reconstruct=assumed)


def assess(book, symbol, *, index=False, liquidity=False, adjusted=False, terms=False, since=None):
    """Допуск данных по потребностям конкретного расчёта. Не является торговым сигналом."""
    if symbol not in ("SBER", "GAZP"):
        raise ValueError("Для стратегий нужны акции рабочего контура")
    issues = []
    if book["reconstruction"]:
        issues.append("доступность восстановлена по закрытиям, без фактической записи")
    for code in [symbol] + (["IMOEX2"] if index else []):
        current = book["symbols"].get(code)
        if not current or not current["rows"]:
            issues.append(f"{code} · нет данных")
            continue
        # До проверки исключений по индексу его нельзя разблокировать сменой окна модели.
        start = None if code == "IMOEX2" else since
        rows = [b for b in current["rows"] if not start or b["date"] >= start]
        if not rows:
            issues.append(f"{code} · нет данных на выбранном отрезке")
            continue
        if any(not b["valid"] for b in rows):
            issues.append(f"{code} · нарушение OHLC")
        if any(b["conflict"] for b in rows):
            issues.append(f"{code} · конфликт календаря")
        if any(not b["source"] or b["source"].startswith("built") for b in rows):
            issues.append(f"{code} · есть заменённые свечи или нет источника")
        if any((not start or x["date"] >= start) and x["reason"] in ("missing", "market_only")
               for x in current["absences"]):
            issues.append(f"{code} · пропуск или нет подтверждения сессии")
        if current["limits"]:
            issues.append(f"{code} · неполный ответ ISS")
        if current["stale_days"] > 0 and any(x["reason"] != "closed" and x["date"] > rows[-1]["date"]
                                             for x in current["absences"]):
            issues.append(f"{code} · свежесть не подтверждена")
        if code == "IMOEX2":
            if any(not b["sessions"] for b in rows):
                issues.append("IMOEX2 · нет привязки сессии")
            if not book["symbols"].get(symbol, {}).get("rows") or rows[-1]["date"] != book["symbols"][symbol]["rows"][-1]["date"]:
                issues.append("IMOEX2 · нет общей конечной даты")
            continue
        if any(not b["sessions"] for b in rows):
            issues.append(f"{code} · нет сверки по бумаге на части дат")
        if liquidity and any(not numeric(b[k]) or b[k] <= 0 for b in rows for k in ("volume", "value")):
            issues.append(f"{code} · непригодны данные объёма или оборота")
        if adjusted and not current["corporate"]["verified_history"]:
            issues.append(f"{code} · нет непрерывной истории корпоративных действий")
        state = current["registry"]["current"]
        fields = state["fields"] if state else {}
        if fields.get("state") in ("suspended", "delisted"):
            issues.append(f"{code} · приостановка или прекращение торгов")
        if terms:
            if fields.get("state") != "active" or not all(fields.get(k) for k in ("lot", "tick", "board")):
                issues.append(f"{code} · нет подтверждённых торговых параметров")
    return {"status": "observe" if issues else "usable", "reasons": issues}
