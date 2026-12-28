"""Длинный ряд для контроля качества, без моделирования доходности."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
import json
from statistics import median

from backtesting.pilot import transitions
from market_data.m5_iss import Archive, FROM, HOME, PRICES, SYMBOLS, THROUGH, extract, valid
from market_data.snapshots import ROOT, digest, encode, now, readonly
from research.m1 import save
from research.m5_expiry import HOURS, WINDOWS

TAIL = "2026-12-22"
MARKS = ("09:49", "10:00", "10:15", "18:39")
EVIDENCE = ROOT / "market_data" / "m5_events.json"


def local_snapshot(symbol, home=HOME):
    """Только исторические поля, использованные при сверке. Одна транзакция чтения."""
    path = home / "local" / (symbol + ".json")
    if not path.exists():
        with closing(readonly(ROOT / "data" / "markets" / (symbol + ".sqlite"))) as db:
            db.execute("BEGIN")
            meta = dict(db.execute("select key,value from meta"))
            if [meta.get(k) for k in ("ticker", "board", "engine", "market")] != [symbol,"TQBR","stock","shares"]:
                raise ValueError("Чужая локальная база")
            args = (FROM, THROUGH + " 23:59:59")
            daily, marks, coverage = {}, {}, {}
            for tf, target in (("D", daily), ("1M", marks)):
                clause = "" if tf == "D" else " AND substr(ts,12,5) IN ('09:49','10:00','10:15','18:39')"
                sql = """SELECT ts,open,high,low,close,volume,value FROM candles
                         WHERE timeframe=? AND ts BETWEEN ? AND ?"""
                for stamp, *vals in db.execute(sql + clause, (tf, *args)):
                    if (tf == "D" and stamp[11:] != "00:00:00") or stamp[-3:] != ":00":
                        raise ValueError(f"Неверная метка {stamp}")
                    target[stamp] = dict(zip(PRICES, vals, strict=True))
            for day, count in db.execute("""SELECT substr(ts,1,10), count(*) FROM candles
                    WHERE timeframe='1M' AND ts BETWEEN ? AND ?
                    AND substr(ts,12,5) BETWEEN '10:00' AND '18:39'
                    AND low>0 AND low<=min(open,close) AND high>=max(open,close) AND volume>0 AND value>0
                    GROUP BY substr(ts,1,10)""", args):
                coverage[day] = count
        data = dict(symbol=symbol, daily=daily, minutes=marks, coverage=coverage,
                    observed=now().isoformat(), through=THROUGH)
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, encode(dict(data=data, proof=digest(data))))
    src = json.loads(path.read_bytes())
    data = src["data"]
    if (src["proof"] != digest(data) or data["through"] != THROUGH or data["symbol"] != symbol
            or any(not FROM <= ts[:10] <= THROUGH for k in ("minutes", "coverage", "daily") for ts in data[k])):
        raise ValueError(f"Нарушен снимок {symbol}")
    return src


def corporate():
    evidence = json.loads(EVIDENCE.read_bytes())
    base = json.loads((ROOT / "market_data" / "evidence.json").read_bytes())
    result = []
    for item in base["events"]:
        if item["symbol"] not in SYMBOLS:
            continue
        result.append(dict(symbol=item["symbol"], date=item.get("record", item["effective"]),
                           type="records" if item["kind"] == "dividend" else item["kind"],
                           value=item.get("value"), published=item.get("published"), effective=item["effective"],
                           source=base["sources"][item["source"]]))
    for kind in ("records", "declarations"):
        for symbol, entries in evidence[kind].items():
            for day, value, ref in entries:
                result.append(dict(symbol=symbol, date=day, type=kind, value=value, published=None,
                                   effective=None, source=evidence["sources"][ref]))
    for symbol, day, kind, announced, ref in evidence["restrictions"]:
        if announced[:10] >= day or kind not in ("weekend_closed", "morning_closed"):
            raise ValueError("Не подтверждены условия торгов на дату")
        result.append(dict(symbol=symbol, date=day, type=kind, value=None, published=announced,
                           effective=day, source=evidence["sources"][ref]))
    if any(row["symbol"] not in SYMBOLS or not FROM <= date.fromisoformat(row["date"]).isoformat() <= THROUGH
           or not row["source"].startswith("https://") for row in result):
        raise ValueError("Ошибка реестра корпоративных дат")
    return sorted(result, key=lambda row: (row["symbol"], row["date"]))


def reconcile(local, issue):
    marks = local["minutes"].copy()
    coverage = local["coverage"].copy()
    daily = {k[:10]: row for k, row in issue["daily"].items()}
    if len(daily) != len(issue["daily"]) or any(k[11:] != "00:00:00" for k in issue["daily"]):
        raise ValueError("Повтор или смещение D")
    overrides = defaultdict(list)
    for stamp, bar in sorted({**issue["check"], **issue["tail"]}.items()):
        overrides[stamp[:10]].append((stamp, bar))
    for day, tape in overrides.items():
        d = daily[day]
        if (tape[0][1]["open"] != d["open"] or tape[-1][1]["close"] != d["close"]
                or min(b["low"] for _, b in tape) != d["low"] or max(b["high"] for _, b in tape) != d["high"]
                or sum(b["volume"] for _, b in tape) != d["volume"]):
            raise ValueError(f"Минуты не подтверждают дневную свечу {day}")
        for tag in MARKS:
            marks.pop(day + " " + tag + ":00", None)
        coverage[day] = sum("10:00" <= ts[11:16] <= "18:39" and valid(b) for ts, b in tape)
        marks.update({k: v for k, v in tape if k[11:16] in MARKS})
    return daily, overrides.keys(), marks, coverage


def dates_for(symbol, local, issue, events):
    daily, replaced, marks, coverage = reconcile(local, issue)
    trading = {**issue["old"], **issue["main"]}
    weekends = issue["weekend"]
    actions = defaultdict(list)
    for e in events:
        if ((e["type"] == "weekend_closed" and (e["date"] in daily or weekends.get(e["date"], {}).get("NUMTRADES")))
                or (e["type"] == "morning_closed" and e["date"] + " 09:49:00" in marks)):
            raise ValueError(f"Сделки противоречат ограничению Мосбиржи {symbol} {e['date']}")
        actions[e["date"]].append(e["type"])
    days = sorted(set(daily) | set(trading) | set(weekends) | {k[:10] for k in local["daily"]})
    result = []
    prior, turnover, segment, last, price = 0, [], 0, None, None
    for day in days:
        bar = daily.get(day)
        prev = local["daily"].get(day + " 00:00:00")
        mismatch = bool(prev and bar and any(abs(prev[k] - bar[k]) > 0.001 for k in PRICES))
        main = trading.get(day, {})
        extra = weekends.get(day, {})
        primary, weekend = bool(main.get("NUMTRADES")), bool(extra.get("NUMTRADES"))
        approved = valid(bar) and primary != weekend and (not mismatch or day in replaced)
        gap = (date.fromisoformat(day) - date.fromisoformat(last)).days if last else 0
        reset = (gap > 7 or (not approved and bool(primary or weekend or bar)))
        if reset:
            segment += 1
            prior, turnover, last, price = 0, [], None, None
        liquid = median(turnover[-20:]) if len(turnover) >= 20 else None
        raw = [marks.get(f"{day} {t}:00") for t in MARKS]
        volume = raw[0]["volume"] if valid(raw[0]) else None
        opening = raw[1]["open"] if valid(raw[1]) else None
        pre_status = ("observed" if volume else "morning_closed" if "morning_closed" in actions[day] else
                      "before_start" if day < "2021-12-06" else
                      "before_restart" if "2022-02-28" <= day < "2025-01-27" else "unconfirmed")
        # До открытия известны только вчерашние данные и объём 09:49.
        reason = ("warmup" if prior < 200 or liquid is None else
                  "liquidity" if liquid < 100_000_000 else "09:49" if not volume else
                  "10:00" if not opening else "observed")
        result.append(dict(symbol=symbol, date=day, year=day[:4], segment=segment, reset=reset,
                           code=5 if weekend else main.get("TRADINGSESSION"), primary=primary, weekend=weekend,
                           calendar_day=(extra if weekend else main).get("TRADE_SESSION_DATE"),
                           empty=not primary and not weekend, valid=approved, local=bool(prev),
                           conflict=mismatch, checked=day in replaced, old_close=prev and prev["close"],
                           **{k: bar and bar[k] for k in PRICES}, turnover=main.get("VALUE"),
                           observations=prior, previous_median=liquid, pre_volume=volume, opening=opening,
                           late=valid(raw[2]), last_minute=valid(raw[3]), minutes=coverage.get(day, 0),
                           screen=reason if primary else None, pre_status=pre_status if primary else None,
                           events=actions[day],
                           jump=bool(price and bar and abs(bar["open"] / price - 1) >= .05)))
        if approved:
            prior += 1
            last, price = day, bar["close"]
            if primary:
                if main.get("VALUE"):
                    turnover.append(main["VALUE"])
                else:
                    turnover = []
    return result


def opportunities(rows, rule, through=THROUGH):
    """Проверяется только доступность первого открытия, без цен исполнения и прибыли."""
    segments = defaultdict(list)
    for r in rows:
        if r["valid"]:
            segments[r["segment"]].append(r)
    states = {}
    for part in segments.values():
        states.update(transitions(part, rule, WINDOWS[rule][1]))
    boundary = datetime.fromisoformat(through) + timedelta(days=1)
    for i, item in enumerate(rows):
        if states.get(item["date"]) != "enter":
            continue
        ready = datetime.fromisoformat(item["date"]) + timedelta(days=1)
        reason, moment, day = "pending", boundary, None
        for later in rows[i+1:]:
            day = later["date"]
            if later["segment"] != item["segment"]:
                reason, moment = "break", datetime.fromisoformat(day)
                break
            if later["primary"]:
                reason, moment = later["screen"], datetime.fromisoformat(day) + timedelta(hours=10)
                break
            if states.get(day) == "exit":
                reason, moment = "cancelled", datetime.fromisoformat(day) + timedelta(days=1)
                break
        wait = (moment-ready).total_seconds() / 3600
        outcomes = {f"h{h}": "expired" if wait >= h else reason for h in HOURS}
        yield dict(symbol=item["symbol"], rule=rule, date=item["date"], year=item["year"],
                   resolved=day if reason != "pending" else None, reason=reason, hours=wait, **outcomes)


def stats(rows, entries):
    primary = [x for x in rows if x["primary"]]
    return dict(daily=sum(r["valid"] for r in rows), main=len(primary), empty=sum(r["empty"] for r in rows),
                missing=sum(not r["valid"] and not r["empty"] for r in rows),
                weekend=sum(r["weekend"] for r in rows), gaps=sum(r["reset"] for r in rows),
                added=sum(not r["local"] and r["valid"] for r in rows),
                replaced=sum(r["conflict"] for r in rows), jumps=sum(r["jump"] for r in rows),
                pre=sum(bool(r["pre_volume"]) for r in primary), opens=sum(bool(r["opening"]) for r in primary),
                full=sum(r["minutes"] == 520 for r in primary),
                pass_days=sum(r["screen"] == "observed" for r in primary),
                liquid=sum((r["previous_median"] or 0) >= 100_000_000 for r in primary),
                signals=len(entries), **{f"h{h}": sum(e[f"h{h}"] == "observed" for e in entries) for h in HOURS})


def survey(home=HOME):
    archive = Archive(home / "iss", offline=True)
    events = corporate()
    audit, daily, entries, sources = {}, [], [], {}
    for symbol in SYMBOLS:
        local = local_snapshot(symbol, home)
        sources[symbol] = local["proof"]
        issue = extract(archive, symbol)
        actions = [e for e in events if e["symbol"] == symbol]
        rows = dates_for(symbol, local["data"], issue, actions)
        checks = [x for rule in WINDOWS for x in opportunities(rows, rule)]
        years = {}
        for year in sorted({r["year"] for r in rows}):
            years[year] = stats([r for r in rows if r["year"] == year], [e for e in checks if e["year"] == year])
        valid_days = [r["date"] for r in rows if r["valid"]]
        latest = next(r for r in reversed(rows) if r["primary"])
        audit[symbol] = dict(card=issue["card"], first=valid_days[0], last=valid_days[-1], annual=years,
                             stats=stats(rows, checks), events=actions, median=latest["previous_median"],
                             observed=local["data"]["observed"], by_rule={
                                 rule: {str(h): dict(Counter(e[f"h{h}"] for e in checks if e["rule"] == rule))
                                        for h in HOURS} for rule in WINDOWS})
        daily.extend(rows)
        entries.extend(checks)
    summary = dict(symbols=audit, total=stats(daily, entries), requests=len(archive.requests), sources=sources,
                   proof=digest(archive.requests), evidence=digest(events), daily=digest(daily), entries=digest(entries))
    shared = defaultdict(list)
    for row in daily:
        if row["primary"]:
            shared[row["date"]].append(row)
    summary["segments"] = []
    for label, start, end in (("До вечерней сессии", FROM, "2020-06-21"),
                              ("Код 1 до перерыва", "2020-06-22", "2022-02-27"),
                              ("После перерыва", "2022-02-28", "2024-12-31"),
                              ("2025 год", "2025-01-01", "2025-12-31"),
                              ("2026 год", "2026-01-01", THROUGH)):
        part = [rs for d, rs in shared.items() if start <= d <= end and len(rs) == len(SYMBOLS)]
        ready = [rs for rs in part if all(r["screen"] == "observed" for r in rs)]
        summary["segments"].append(dict(label=label, start=start, end=end, common=len(part), ready=len(ready),
                                        full=sum(all(r["minutes"] == 520 for r in rs) for rs in ready)))
    summary["pre_status"] = dict(Counter(r["pre_status"] for r in daily if r["primary"]))
    return summary, daily, entries, events, archive.requests


if __name__ == "__main__":
    for ticker in SYMBOLS:
        snapshot = local_snapshot(ticker)
        print(ticker, len(snapshot["data"]["daily"]),len(snapshot["data"]["minutes"]),flush=True)
