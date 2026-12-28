"""Сводный проверяемый выпуск по БКС. Данные и автономная копия остаются локально."""
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
import sys

from market_data.snapshots import digest, encode
from research import short_recall, short_restart, short_years, shorts
from research.m1 import save
from research.m678_publish import write_edition
from research.short_plan import BOOK, HOME, VERSION, grid, ledger
from web.routers.shorts import FILES, load, render

DEAL = "symbol opened closed quantity proceeds cover fees borrow compensation net reason residual mark model source".split()
DAILY = "day equity cash held due long short margin margin_call paused fees monthly carry compensation dividends long_net short_net shares".split()
COMMON = "time symbol side kind source".split()
EVENTS = {
    "fills.csv": COMMON+"model reason quantity held price amount fee friction volume remaining stop".split(),
    "orders.csv": COMMON+"model reason qty low high stop reserved nav".split(),
    "costs.csv": COMMON+"quantity amount since base reference".split(),
}
TYPES = {"entry":"fills.csv","exit":"fills.csv","order":"orders.csv","expired":"orders.csv",
         "borrow":"costs.csv","dividend":"costs.csv","monthly":"costs.csv"}


class Table:
    def __init__(self, fields):
        self.buf = io.BytesIO()
        self.stream = io.TextIOWrapper(self.buf, encoding="utf-8-sig", newline="")
        self.row = csv.writer(self.stream).writerow
        self.row(["run", *fields])
        self.count = 0

    def add(self, key, vals):
        self.row([key, *vals])
        self.count += 1

    def bytes(self):
        self.stream.flush()
        return self.buf.getvalue()


def tail(days):
    """С какого дня в конце опыта портфель непрерывно пуст и стоит на паузе."""
    first = None
    for row in reversed(days):
        if row["shares"] or not row["paused"]:
            break
        first = row["day"]
    return first


def export(tables, case, obj, stats):
    key = case.key
    days, deals = obj["days"], obj["deals"]
    if (digest(days) != stats["daily_proof"] or len(deals) != stats["opened"]
            or sum(Decimal(d["net"]) for d in deals) != Decimal(str(stats["short_net"]))):
        raise ValueError("Нарушена сверка выгрузки " + key)
    stats["frozen"] = tail(days)
    daily = tables["daily.csv" if case.period == "all" else
                   "halves.csv" if case.period in ("A", "B") else "years.csv"]
    for day in days[1:]:
        daily.add(key, [day[k] for k in DAILY[:-1]] + [encode(day["shares"]).decode()])
        for e in day["events"]:
            dest = TYPES[e["kind"]]
            tables[dest].add(key, [day["day"]] + [e.get(f) for f in EVENTS[dest]])
    positions = []
    for d in sorted(deals, key=lambda x: (x["opened"], x["symbol"])):
        vals = [d[k] for k in DEAL]
        tables["shorts.csv"].add(key, vals)
        positions.append(vals)
    return positions


def build():
    main, years, recall = shorts.load(), short_years.load(), short_recall.get()
    series = ((main, grid(), BOOK), (years, short_years.cases(), short_years.BOOK),
              (recall, short_recall.cases(), short_recall.BOOK),
              (short_restart.get(), short_restart.cases(), short_restart.BOOK))
    columns = sorted(next(iter(main["results"].values()))) + ["frozen","resumes"]
    tables = {k: Table(DAILY) for k in ("daily.csv","halves.csv","years.csv")}
    tables.update({k: Table(["day"] + f) for k, f in EVENTS.items()})
    tables.update({"summary.csv": Table(columns), "shorts.csv": Table(DEAL)})
    positions, results, checks = {}, {}, {}
    for study, trials, book in series:
        proof = study["registration"]
        if study["failed"] or study["ledger"] != ledger.audit(book):
            raise ValueError("Не подтверждён журнал " + proof)
        checks[proof] = study["ledger"]
        for t in trials:
            stats = study["results"][t.key].copy()
            stats.setdefault("resumes", 0)
            if t.key in results:
                raise ValueError("Дубль " + t.key)
            positions[t.key] = export(tables, t, shorts.saved(proof, t), stats)
            tables["summary.csv"].add(t.key, [stats[k] for k in columns])
            results[t.key] = stats
        print(proof[:8], len(results), flush=True)
    counts = {k:v.count for k,v in tables.items()}
    if (len(results) != 2496 or set(tables) != set(FILES)
            or sum(counts[x] for x in ("daily.csv","halves.csv","years.csv")) != sum(x["days"] for x in results.values())
            or counts["fills.csv"] != sum(x["slices"] for x in results.values())
            or counts["shorts.csv"] != sum(x["opened"] for x in results.values())):
        raise ValueError("Не сходятся размеры таблиц")
    files = {k:v.bytes() for k,v in tables.items()}
    return dict(version=VERSION, through=main["through"], admission=False, source=main["source"],
                counts=counts, checks=checks, results=results, positions=positions, fields=DEAL,
                files={k:sha256(v).hexdigest() for k,v in files.items()}), files


def prepare():
    data, files = build()
    folder = HOME/digest(data)
    folder.mkdir(exist_ok=True, parents=True)
    for name, blob in files.items():
        save(folder/name, blob)
    save(folder/"report.json", encode(data))
    print(folder, data["counts"])


def publish(verify=False, prepared=None):
    if prepared:
        if len(prepared) != 64 or any(c not in "0123456789abcdef" for c in prepared):
            raise ValueError("Неверный адрес выпуска")
        folder = HOME/prepared
        data = json.loads((folder/"report.json").read_bytes())
        files = {name:(folder/name).read_bytes() for name in FILES}
        if digest(data) != prepared or {n: sha256(b).hexdigest() for n,b in files.items()} != data["files"]:
            raise ValueError("Повреждён выпуск")
    else:
        data, files = build()
    write_edition(data, files, HOME, render, load, verify)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        publish("--verify" in sys.argv, sys.argv[2] if sys.argv[1:2] == ["--prepared"] else None)
