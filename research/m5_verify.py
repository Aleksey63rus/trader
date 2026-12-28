"""Повторная проверка опубликованных исполнений по исходным D и 1M без симулятора."""
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal as D, ROUND_CEILING
import json

from backtesting.pilot_input import OUTPUT, SNAPSHOT
from market_data.snapshots import HOME, checksum, digest, readonly, verify
from research.m5_protocol import BOOK, DOCUMENT
from scenario_journal import ledger
from web.routers.pilot import load_report, render


def check_symbol(db, symbol, results, *, expiry=False):
    counts = Counter()
    lot = 1 if symbol == "SBER" else 10
    for key,item in results.items():
        factor = 2 if item["profile"] == "cost" else 1
        levels = {}
        for row in item["curve"]:
            day, used = row["day"], 0
            for event in row["events"]:
                if event["symbol"] != symbol:
                    continue
                if event["kind"] == "decision" and event["stop"] is not None:
                    cl, = db.execute("SELECT close FROM candles WHERE timeframe='D' AND ts=?",
                                     (day+" 00:00:00",)).fetchone()
                    if D(event["stop"]) != D(int(D(str(cl))*96))/100:
                        raise ValueError(f"Защита {key} {day}")
                    levels[event["source"]] = D(event["stop"])
                    counts["levels"] += 1
                if event["kind"] not in ("buy","sell"):
                    continue
                tag = event["time"]
                ref,low = db.execute("SELECT open,low FROM candles WHERE timeframe='1M' AND ts=?",
                                     (day+" "+tag+":00",)).fetchone()
                ref = D(str(ref))
                if event["reason"] in ("Защита","Разрыв через защиту","Открытие через защиту"):
                    stop = levels[event["entry_source"]]
                    if D(str(low)) > stop:
                        raise ValueError(f"Нет касания {key} {day}")
                    counts["protective"] += 1
                    counts["gaps"] += int(ref < stop)
                    ref = min(ref,stop)
                elif tag != ("10:15" if item["profile"] == "late" else "10:00"):
                    raise ValueError(f"Время исполнения {key} {day}")
                buy = event["kind"] == "buy"
                price = ref + (1 if buy else -1)*D("0.02")*factor
                quantity = event["quantity"]
                if price != D(event["price"]) or quantity % lot or quantity <= 0:
                    raise ValueError(f"Цена или лот {key} {day}")
                if buy and item["rule"] != "hold":
                    issued = date.fromisoformat(event["source"].split("/")[1])
                    ready = datetime.combine(issued + timedelta(days=1), datetime.min.time())
                    hours = item["hours"] if expiry else 24
                    age = datetime.fromisoformat(day + "T" + tag) - ready
                    if (hours not in (24, 48, 72) or not timedelta(minutes=15) < age < timedelta(hours=hours)
                            or ref <= levels[event["source"]]):
                        raise ValueError(f"Недоступный вход {key} {day}")
                fee = (price*lot*D("0.0005")*factor).quantize(D("0.01"),rounding=ROUND_CEILING)
                if fee*(quantity//lot) != D(event["fee"]):
                    raise ValueError(f"Комиссия {key} {day}")
                used += quantity
                counts["fills"] += 1
            if used:
                volume, = db.execute("SELECT volume FROM candles WHERE timeframe='1M' AND ts=?",
                                     (day+" 09:49:00",)).fetchone()
                if used*10 > volume:
                    raise ValueError(f"Превышение доступного объёма {key} {day}")
                counts["volume"] += 1
    return counts


def audit():
    report = load_report(OUTPUT)
    folder = HOME / "snapshots" / SNAPSHOT
    verify(folder)
    plan = json.loads((OUTPUT/"registry"/(report["protocol"]+".json")).read_bytes())
    if digest(plan)!=report["protocol"] or digest(DOCUMENT.read_text(encoding="utf8"))!=plan["document"]:
        raise ValueError("Сменился протокол")
    journal = ledger.audit(BOOK)
    streams = [ledger.history(BOOK, h["id"]) for h in ledger.catalog(BOOK) if h["kind"]=="experiment"]
    shared, = [s for s in streams if s["events"][0]["body"]["parameters"]["proof"] == report["protocol"]]
    attempts = {"/".join(e["body"]["parameters"][k] for k in ("universe","rule","profile")):
                e["body"]["metrics"] for e in shared["events"]
                if e["kind"]=="attempt" and e["body"]["status"]=="finished"}
    if set(attempts)!=set(plan["attempts"]) or set(attempts)!=set(report["results"]):
        raise ValueError("В журнале другая выборка")
    for key, values in attempts.items():
        if any(report["results"][key]["metrics"][k]!=v for k,v in values.items()):
            raise ValueError("Показатели не соответствуют записи М2")
    base = OUTPUT / digest(report)
    edition = base / digest(render(report,offline=True))
    files = json.loads((edition/"checksums.json").read_bytes())
    for name in ("summary.csv","events.csv","daily.csv","report.json","index.html"):
        if checksum((edition if name=="index.html" else base)/name)!=files[name]:
            raise ValueError(f"Изменена выгрузка {name}")
    total = Counter()
    for symbol in ("SBER","GAZP"):
        with closing(readonly(folder/(symbol+".sqlite"))) as conn:
            total.update(check_symbol(conn,symbol,report["results"]))
    print(edition/"index.html",dict(total),journal)
    return total


if __name__ == "__main__":
    audit()
