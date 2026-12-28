"""Только изученные даты пилота М5. Отдельно проверяем календарь и минутные цены."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal as D
import json
from pathlib import Path

from backtesting.portfolio import Bar
from market_data.snapshots import HOME, ROOT, digest, encode, now, readonly
from market_data.sources import HOST, rows, verified_session
from market_data.view import assess, materialize, numeric
from trend_models.rules import START, STOCKS, timeline
from trend_models.service import published

OUTPUT = ROOT / "data" / "research" / "m5_20261228"
SNAPSHOT = "691ec90a5fcf2665568cf5e76d40c466ee14004184feb569ed3caa19e548955a"
FIRST, LAST = "2026-08-07", "2026-12-26"
UNTIL = (date.fromisoformat(LAST) + timedelta(days=1)).isoformat()
LOTS = {"SBER": 1, "GAZP": 10}
TICK = D("0.01")
VERSION = "pilot-1"


def primary_sessions(symbol, fetch):
    start, total, days = 0, None, []
    while True:
        raw = fetch(symbol, start)
        cursor, = rows(raw, "history.cursor")
        batch = rows(raw, "history")
        if cursor["INDEX"] != start or total not in (None, cursor["TOTAL"]) or not batch:
            raise ValueError("Неполный календарь основной сессии")
        total = cursor["TOTAL"]
        for row in batch:
            day = row["TRADEDATE"]
            if (row["BOARDID"] != "TQBR" or row["SECID"] != symbol or row["TRADINGSESSION"] != 1
                    or not FIRST <= day <= LAST or day != date.fromisoformat(day).isoformat()
                    or row["TRADE_SESSION_DATE"] not in (day, None) or not row["NUMTRADES"]
                    or (days and day <= days[-1])):
                raise ValueError(f"Проверьте основную сессию {symbol} {day}")
            days.append(day)
        start += len(batch)
        if start >= total:
            if start != total:
                raise ValueError("Длина ответа ISS изменилась")
            return days


def capture_calendar(output=OUTPUT):
    path = output / "sessions.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if digest(saved["data"]) != saved["proof"]:
            raise ValueError("Повреждена сохранённая сверка ISS")
        return saved
    requests = []
    with verified_session("Investor/M5-calendar") as client:
        def fetch(symbol, start):
            endpoint = f"history/engines/stock/markets/shares/boards/TQBR/securities/{symbol}.json"
            fields = "BOARDID,SECID,TRADINGSESSION,TRADEDATE,TRADE_SESSION_DATE,NUMTRADES"
            response = client.get(HOST + endpoint, timeout=25, params={
                "from": FIRST, "till": LAST, "tradingsession": 1, "start": start,
                "iss.meta": "off", "history.columns": fields})
            response.raise_for_status()
            raw = response.json()
            requests.append(dict(url=response.url, observed=now().isoformat(), proof=digest(raw)))
            return raw
        sessions = {s: primary_sessions(s, fetch) for s in STOCKS}
    if sessions[STOCKS[0]] != sessions[STOCKS[1]]:
        raise ValueError("Списки основных сессий не совпали")
    data = dict(sessions=sessions, requests=requests)
    output.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(encode(dict(data=data, proof=digest(data))))
    return dict(data=data, proof=digest(data))


@dataclass(frozen=True)
class Minute:
    tag: str
    open: D
    high: D
    low: D
    close: D
    volume: int


@dataclass(frozen=True)
class Tape:
    available: int
    prices: tuple[Minute, ...]

    def quote(self, symbol, moment):
        period = [m for m in self.prices if m.tag >= moment]
        if not period or period[0].tag != moment:
            raise ValueError("Отсутствует первая минута исполнения")
        return Bar(issuer=symbol, sector=symbol, group=symbol, lot=LOTS[symbol], tick=TICK,
                   available=self.available, floor=TICK, ceiling=10**9,
                   open=period[0].open, high=max(m.high for m in period),
                   low=min(m.low for m in period), close=period[-1].close)


def load_minutes(db: Path, days: set[str]) -> dict[str, Tape]:
    series = {day: {} for day in days}
    with closing(readonly(db)) as conn:
        for ts, op, hi, lo, cl, vol, source in conn.execute("""
            SELECT ts,open,high,low,close,volume,source FROM candles
            WHERE timeframe='1M' AND ts>=? AND ts<?
            AND (substr(ts,12,5)='09:49' OR substr(ts,12,5) BETWEEN '10:00' AND '18:39')
            ORDER BY ts""", (FIRST, UNTIL)):
            day, tag = ts[:10], ts[11:16]
            if day not in days:
                continue
            if (not source or source.startswith("built") or tag in series[day] or ts != f"{day} {tag}:00"
                    or not all(numeric(x) and x > 0 for x in (op,hi,lo,cl,vol)) or vol != int(vol)
                    or not lo <= min(op, cl) <= max(op, cl) <= hi
                    or any(D(str(x)) % TICK for x in (op,hi,lo,cl))):
                raise ValueError(f"Недопустимая минута {db.stem} {ts}")
            series[day][tag] = Minute(tag, *(D(str(x)) for x in (op,hi,lo,cl)), int(vol))
    tapes = {}
    for day, bars in series.items():
        if not {"09:49","10:00","10:15","18:39"}.issubset(bars):
            raise ValueError(f"Нет обязательной метки {db.stem} {day}")
        available = bars.pop("09:49").volume
        tapes[day] = Tape(available, tuple(bars.values()))
    return tapes


@dataclass
class Study:
    days: list[str]
    main: list[str]
    daily: dict
    tapes: dict
    evidence: dict


def prepare(home=HOME, output=OUTPUT):
    folder = published(home)
    if folder.name != SNAPSHOT:
        raise ValueError("Нужна зарегистрированная версия М1 для пилота")
    book = materialize(folder)
    calendar = capture_calendar(output)
    daily, tapes, evidence = {}, {}, {}
    common = main = None
    for symbol in STOCKS:
        item = book["symbols"][symbol]
        if assess(book, symbol, since=START, liquidity=True)["status"] != "usable":
            raise ValueError(f"М1 не подтверждает цены и объёмы {symbol}")
        if any(event["kind"] in ("split", "dividend", "suspension", "delist")
               and FIRST <= event["effective"] <= LAST for event in item["events"]):
            raise ValueError("На изучаемом участке есть событие. Требуется проверка протокола")
        raw = [r for r in item["rows"] if START <= r["date"] <= LAST]
        states = timeline(raw, item["absences"], through=LAST)
        dates = [r["day"] for r in states if r["group"]["status"] != "incomplete"]
        sessions = [r["date"] for r in raw if r["date"] in dates and r["sessions"] == ["3"]]
        if (len(dates) != 134 or dates[0] != FIRST or dates[-1] != LAST or len(sessions) != 100
                or sessions != calendar["data"]["sessions"][symbol]
                or common not in (None, dates) or main not in (None, sessions)):
            raise ValueError(f"Несовпадение дат М1, М3 и ISS для {symbol}")
        common, main = dates, sessions
        daily[symbol] = raw
        tapes[symbol] = load_minutes(folder / (symbol + ".sqlite"), set(main))
        missing = {d: 520-len(t.prices) for d,t in tapes[symbol].items() if len(t.prices) != 520}
        evidence[symbol] = dict(missing=missing, minutes=sum(len(t.prices) for t in tapes[symbol].values()))
    return Study(common, main, daily, tapes, dict(snapshot=SNAPSHOT, calendar=calendar["proof"],
                 observed=book["observed"], stocks=evidence))
