"""Отдельный архив новых наблюдений. Веб-слою доступна только сводка поступлений."""
from contextlib import closing
from datetime import date, datetime, timedelta
import json
import re
import sqlite3
import zlib

from requests import RequestException

from market_data.m5_iss import Archive, HOME, SYMBOLS, THROUGH, candles, history, security, valid
from market_data.snapshots import ROOT, digest, encode, now, readonly

STORE = ROOT / "data" / "journals" / "m5" / "forward"
ACTIVE = "enabled.json"
DB = "observations.sqlite"
PAIR = ("SBER", "GAZP")
SIZES = (126, 126, 252)
FIRST = date.fromisoformat(THROUGH) + timedelta(days=1)


def enable(proof, folder=STORE):
    if not re.fullmatch("[0-9a-f]{64}", proof):
        raise ValueError("Некорректная ссылка на регистрацию")
    spec = json.loads((HOME / "registry" / (proof + ".json")).read_bytes())
    if (digest(spec) != proof or spec["screen"] != SYMBOLS or spec["development_end"] != THROUGH
            or spec["forward"] != list(SIZES)):
        raise ValueError("Не найден план отложенных наблюдений")
    source = Archive(HOME / "iss", offline=True)
    linked = {history(source.get, s, 5, "2025-01-01", THROUGH)[THROUGH]["TRADE_SESSION_DATE"] for s in PAIR}
    if len(linked) != 1 or not next(iter(linked)):
        raise ValueError("Не установлена граница выходных")
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(plan=proof, through=THROUGH, embargo=linked.pop(), symbols=SYMBOLS, sizes=list(SIZES))
    path = folder / ACTIVE
    if not path.exists():
        with path.open("xb") as f:
            f.write(encode(dict(config=config, proof=digest(config))))
    if settings(folder) != config:
        raise ValueError("Другой план уже включён")


def settings(folder):
    saved = json.loads((folder / ACTIVE).read_bytes())
    cfg = saved["config"]
    if (saved["proof"] != digest(cfg) or cfg["through"] != THROUGH or cfg["symbols"] != SYMBOLS
            or cfg["sizes"] != list(SIZES) or cfg["embargo"] <= THROUGH):
        raise ValueError("Нарушены границы архива М5")
    return cfg


def fetch_day(day):
    if not THROUGH < day < now().date().isoformat():
        raise ValueError("Только закрытый новый день")
    source = Archive(None)
    data, cards = {}, {}
    try:
        for symbol in SYMBOLS:
            get = source.get
            try:
                cards[symbol] = security(get, symbol)
                main = history(get, symbol, 1, day, day).get(day)
                weekend = history(get, symbol, 5, day, day).get(day)
                bars = candles(get, symbol, 24, day, day)
                tape = candles(get, symbol, 1, day, day) if bars else {}
                data[symbol] = dict(main=main, weekend=weekend, daily=bars, minutes=tape)
            except (RequestException, ValueError, KeyError, TypeError) as exc:
                if symbol in PAIR:
                    raise
                # Недоступность кандидата не должна лишать нас первого наблюдения пары.
                cards[symbol] = None
                data[symbol] = dict(unavailable=type(exc).__name__)
    finally:
        source.client.close()
    return dict(day=day, data=data, cards=cards, sources=source.requests, observed=now().isoformat())


def classify(row, day):
    if "unavailable" in row:
        return "incomplete"
    main, extra = row["main"], row["weekend"]
    regular = bool(main and main["NUMTRADES"])
    weekend = bool(extra and extra["NUMTRADES"])
    if not regular and not weekend and not row["daily"] and not row["minutes"]:
        return "empty"
    bar = row["daily"].get(day + " 00:00:00")
    tape = row["minutes"]
    if (regular == weekend or not valid(bar) or len(row["daily"]) != 1 or not tape
            or any(t[:10] != day or b["begin"] != t or not valid(b) for t, b in tape.items())):
        return "incomplete"
    ordered = [tape[t] for t in sorted(tape)]
    if (ordered[0]["open"] != bar["open"] or ordered[-1]["close"] != bar["close"]
            or min(b["low"] for b in ordered) != bar["low"] or max(b["high"] for b in ordered) != bar["high"]
            or sum(b["volume"] for b in ordered) != bar["volume"]):
        return "incomplete"
    if weekend:
        return "weekend" if extra["TRADE_SESSION_DATE"] and extra["TRADE_SESSION_DATE"] > day else "incomplete"
    tags = {k[11:16] for k in tape if k.endswith(":00")}
    if (main["TRADE_SESSION_DATE"] not in (None, day) or "09:49" not in tags
            or sum("10:00" <= tag <= "18:39" for tag in tags) != 520):
        return "incomplete"
    return "main"


def receipt(sample, cfg):
    day, at = sample["day"], datetime.fromisoformat(sample["observed"])
    d = date.fromisoformat(day)
    if (d < FIRST or d >= at.date() or at > now() or set(sample["data"]) != SYMBOLS.keys()
            or set(sample["cards"]) != SYMBOLS.keys()):
        raise ValueError("Пересечение с разработкой, незакрытый день или неполный список")
    for s, record in sample["data"].items():
        if "unavailable" in record:
            if s in PAIR or set(record) != {"unavailable"} or sample["cards"][s] is not None:
                raise ValueError("Нет обязательной бумаги или повреждена отметка о пропуске")
            continue
        if sample["cards"][s]["ISIN"] != SYMBOLS[s]:
            raise ValueError("Подмена бумаги")
        for field, code in (("main", 1), ("weekend", 5)):
            item = record[field]
            if item and (item["TRADEDATE"], item["SECID"], item["BOARDID"], item["TRADINGSESSION"]) != (
                    day, s, "TQBR", code):
                raise ValueError("Сессия из другого дня или режима")
        if any(ts[:10] != day or bar["end"][:10] != day for k in ("daily", "minutes")
               for ts, bar in record[k].items()):
            raise ValueError("Смешаны дни")
    labels = {s: classify(item, day) for s, item in sample["data"].items()}
    kinds = {labels[s] for s in PAIR}
    timely = at < datetime.combine(d + timedelta(days=1), datetime.min.time()) + timedelta(hours=10)
    status = ("embargo" if day <= cfg["embargo"] else
              "late" if kinds == {"main"} and not timely else next(iter(kinds)) if len(kinds) == 1 else "incomplete")
    return dict(day=day, seen=sample["observed"], status=status, count=sum(
        label in ("main", "weekend") for label in labels.values()), fingerprint=digest(sample["data"]),
        pair=digest([sample["data"][s] for s in PAIR]), payload=digest(sample), plan=cfg["plan"])


def append(sample, folder=STORE):
    cfg = settings(folder)
    meta = receipt(sample, cfg)
    with closing(sqlite3.connect(folder / DB, timeout=30)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS receipts(
            seq INTEGER PRIMARY KEY, day TEXT NOT NULL, meta BLOB NOT NULL, proof TEXT UNIQUE, payload BLOB NOT NULL)""")
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS no_{op} BEFORE {op} ON receipts
                       BEGIN SELECT RAISE(ABORT,'append only'); END""")
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT meta FROM receipts WHERE day=? ORDER BY seq DESC LIMIT 1", (meta["day"],)).fetchone()
        if old and json.loads(old[0])["fingerprint"] == meta["fingerprint"]:
            return False
        parent = db.execute("SELECT proof FROM receipts ORDER BY seq DESC LIMIT 1").fetchone()
        proof = digest([parent[0] if parent else cfg["plan"], meta])
        db.execute("INSERT INTO receipts(day,meta,proof,payload) VALUES(?,?,?,?)",
                   (meta["day"], encode(meta), proof, zlib.compress(encode(sample))))
    return True


def status(folder=STORE, *, verify=False):
    cfg = settings(folder)
    previous = cfg["plan"]
    initial, conflicts, revisions = {}, set(), 0
    if (folder / DB).is_file():
        with closing(readonly(folder / DB)) as db:
            fields = "day,meta,proof" + (",payload" if verify else "")
            for day, raw, proof, *data in db.execute(f"SELECT {fields} FROM receipts ORDER BY seq"):
                meta = json.loads(raw)
                if (digest([previous, meta]) != proof or meta["day"] != day or meta["plan"] != cfg["plan"]
                        or (verify and receipt(json.loads(zlib.decompress(data[0])), cfg) != meta)):
                    raise ValueError("Не подтверждена целостность отложенного архива")
                previous = proof
                if day in initial:
                    revisions += 1
                    if initial[day]["pair"] != meta["pair"]:
                        conflicts.add(day)
                else:
                    initial[day] = meta
    # Места фиксируются по первому поступлению. Поправка не сдвигает границы следующих участков.
    eligible = sorted(day for day, x in initial.items() if x["status"] == "main")
    parts, offset = [], 0
    for size in SIZES:
        taken = eligible[offset:offset+size]
        parts.append(dict(size=size, count=sum(day not in conflicts for day in taken)))
        offset += size
    return dict(through=THROUGH, embargo=cfg["embargo"], days=len(initial), latest=max(initial, default=None),
                instruments=sum(m["count"] for m in initial.values()), revisions=revisions, conflicts=len(conflicts),
                excluded=sum(m["status"] in ("incomplete", "late") for m in initial.values()),
                parts=parts, plan=cfg["plan"], proof=previous)


def collect(folder=STORE, *, review_all=False):
    end = now().date()
    current = status(folder)
    # Пропущенные дни сохраняем с фактическим временем получения. Перепроверяем последние двое суток.
    start = FIRST if review_all or not current["latest"] else max(
        FIRST, date.fromisoformat(current["latest"]) - timedelta(days=1))
    while start < end:
        append(fetch_day(start.isoformat()), folder)
        start += timedelta(days=1)
    return status(folder)


if __name__ == "__main__":
    import argparse

    args = argparse.ArgumentParser()
    args.add_argument("--enable", metavar="PLAN")
    args.add_argument("--collect", action="store_true")
    args.add_argument("--recheck", action="store_true")
    options = args.parse_args()
    if options.enable:
        enable(options.enable)
    if options.collect or options.recheck:
        collect(review_all=options.recheck)
    print(status(verify=True))
