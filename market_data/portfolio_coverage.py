"""Покрытие входных данных М4 по уже изученному периоду М3. Без исполнения сделок."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import date, timedelta
import hashlib
import json

from market_data.events import registry, visible_events
from market_data.snapshots import HOME, digest, local, now, readonly
from market_data.view import materialize, numeric
from trend_models.rules import START, STOCKS, VERSION as TREND_VERSION, timeline
from trend_models.service import published

VERSION = "portfolio-coverage-v2"
STUDIED_THROUGH = "2026-12-26"
# В М1 нет этих полей на момент открытия. Нельзя заменить их итогом дня.
MISSING_INPUTS = {
    "main": "Открытие и диапазон именно основной сессии",
    "band": "Границы допустимых цен на момент исполнения",
    "capacity": "Доступный до сделки объём в акциях",
    "settlement": "Дата расчёта продажи по календарю расчётов",
}


def historical_terms(symbol, day, sources, facts, observed):
    """Реконструкция на 00:00 МСК по датам публикации. Не утверждает фактическое получение."""
    at = local(day)
    card = sources["symbols"][symbol]
    events = visible_events(facts["events"], symbol, at, observed=observed, reconstruct=True)
    record = registry(card, facts["instruments"][symbol], events, at)["current"]
    fields = record["fields"] if record else {}
    return dict(lot=fields.get("lot"), tick=fields.get("tick"),
                board=fields.get("board"), state=fields.get("state"))


def signal_dates(item):
    """К будущим датам правила М3 не применяем. После пропуска прогрев повторяется."""
    history = timeline(item["rows"], item["absences"], through=STUDIED_THROUGH)
    return {r["day"] for r in history if r["group"]["status"] != "incomplete"}


def minute_marks(folder, symbol):
    """Для диагностики различия открытий. Повторные и некачественные метки не сравниваем."""
    end = (date.fromisoformat(STUDIED_THROUGH) + timedelta(days=1)).isoformat()
    marks = {}
    with closing(readonly(folder / (symbol + ".sqlite"))) as conn:
        rows = conn.execute("""
            SELECT ts,open,high,low,close,volume,source FROM candles
            WHERE timeframe='1M' AND ts>=? AND ts<? AND substr(ts,12,5)='10:00'
            ORDER BY ts
        """, (START, end))
        for ts, op, high, low, close, volume, source in rows:
            day = ts[:10]
            if (day in marks or ts != day + " 10:00:00" or not source or source.startswith("built")
                    or not all(numeric(x) and x > 0 for x in (op, high, low, close, volume))
                    or not low <= min(op, close) <= max(op, close) <= high):
                marks[day] = None
            else:
                marks[day] = op
    return marks


def summarize(book, sources, facts, marks=None):
    items = {k: book["symbols"][k] for k in STOCKS}
    indices = {k: {r["date"]: r for r in x["rows"] if r["date"] >= START} for k, x in items.items()}
    common = set.intersection(*(signal_dates(x) for x in items.values()))
    observed = local(book["observed"])
    future = set.intersection(*(set(index) for index in indices.values()))
    new_dates = sum(STUDIED_THROUGH < d < observed.date().isoformat() for d in future)
    rows, dates, sessions = [], {}, Counter()
    for day in sorted(common):
        pair = [indices[k][day] for k in STOCKS]
        labels = {r["trade_day"] for r in pair}
        codes = {tuple(r["sessions"]) for r in pair}
        trade_day = next(iter(labels)) if len(labels) == 1 else None
        code = pair[0]["sessions"][0] if len(codes) == 1 and len(pair[0]["sessions"]) == 1 else None
        dates[day] = trade_day
        sessions[code or "?"] += 1
        for symbol, row in zip(STOCKS, pair, strict=True):
            terms = historical_terms(symbol, day, sources, facts, observed)
            volume = all(numeric(row.get(k)) and row[k] > 0 for k in ("volume", "value"))
            mark = (marks or {}).get(symbol, {}).get(day)
            rows.append(dict(symbol=symbol, day=day, trade_day=trade_day, session=code,
                             day_volume_and_value=volume, hours=bool(row["start"] and row["end"]),
                             different_at_1000=None if mark is None else mark != row["open"],
                             **terms))

    groups = Counter(v for v in dates.values() if v)
    coverage = {}
    for symbol, item in items.items():
        stock = [r for r in rows if r["symbol"] == symbol]
        coverage[symbol] = dict(
            days=sum(d <= STUDIED_THROUGH for d in indices[symbol]),
            lot=sum(bool(r["lot"]) for r in stock),
            tick=sum(bool(r["tick"]) for r in stock),
            hours=sum(r["hours"] for r in stock),
            volume=sum(r["day_volume_and_value"] for r in stock),
            minutes=sum(r["different_at_1000"] is not None for r in stock),
            different=sum(r["different_at_1000"] is True for r in stock),
            terms=sum(bool(r["lot"] and r["tick"] and r["board"] == "TQBR" and r["state"] == "active")
                      for r in stock),
            actions=bool(item["corporate"]["verified_history"]),
            limits=item["limits"],
        )
    return dict(version=VERSION, models=TREND_VERSION, snapshot=book["snapshot"],
                observed=book["observed"], start=START, studied_through=STUDIED_THROUGH,
                first=min(common, default=None), last=max(common, default=None), common=len(common),
                sessions=dict(sessions), unknown_trade_day=len(common)-sum(groups.values()),
                trade_days=len(groups), multiple=sum(n > 1 for n in groups.values()),
                beyond_cutoff=sum(t > STUDIED_THROUGH for t in groups),
                new_dates=new_dates, coverage=coverage, missing=MISSING_INPUTS, rows=rows)


def inspect(home=HOME, *, clock=now):
    folder = published(home)
    # materialize сверяет все контрольные суммы, включая три SQLite и календарь.
    book = materialize(folder)
    if local(book["observed"]) > local(clock()):
        raise ValueError("Снимок датирован будущим")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if digest(manifest) != book["snapshot"]:
        raise ValueError("Сменился паспорт снимка М1")

    def pinned(name):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError("Сменился справочник внутри снимка")
        return json.loads(raw)

    marks = {symbol: minute_marks(folder, symbol) for symbol in STOCKS}
    report = summarize(book, pinned("iss.json"), pinned("events.json"), marks)
    if folder != published(home):
        raise ValueError("Во время проверки сменилась опубликованная версия М1")
    return dict(report, proof=digest(report))
