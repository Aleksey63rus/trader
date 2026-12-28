"""Дополнение принятого снимка М5. Доступ к отдельному архиву новых сессий не нужен."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import zlib

from market_data.m5_depth import primary_tape, PREVIOUS, PRICES, Archive, extract
from market_data.m5_terms import source_data, THROUGH, SYMBOLS
from market_data.moex_hours import hours, CHANGES
from market_data.snapshots import ROOT, readonly, digest, encode
from research.m1 import save

HOME = ROOT / "data/research/m678_20261228"
SOURCE = "629f440f85fd383bd0eb3fe8aa71f40ead4b34052e85622a065f52f992e0886e"
PATH = HOME / "inputs.json.z"


def extra_minutes(symbol, rows):
    """Восстанавливаем только изменённые дни и прогрев 09:00. Пропуски остаются пропусками."""
    issue = extract(Archive(PREVIOUS/"iss", offline=True), symbol)
    special = defaultdict(list)
    for stamp, row in sorted({**issue["check"], **issue["tail"]}.items()):
        special[stamp[:10]].append((stamp, *(row[k] for k in PRICES)))
    result = {}
    with closing(readonly(ROOT / "data/markets" / (symbol+".sqlite"))) as db:
        db.execute("BEGIN")
        for r in rows:
            d = r["date"]
            if not r["primary"] or (d < "2026-03-23" and d != "2024-11-07"):
                continue
            h = hours(d, primary=True, morning="morning_closed" not in r["events"])
            raw = special.get(d)
            if raw is None:
                raw = db.execute("""SELECT ts,open,high,low,close,volume,value FROM candles
                    WHERE timeframe='1M' AND ts BETWEEN ? AND ? ORDER BY ts""",
                    (d+" 09:00:00", d+" 18:54:59")).fetchall()
            stamps = [x for x in raw if "09:00" <= x[0][11:16] < h.end]
            old = primary_tape(d, (x for x in stamps if "10:00" <= x[0][11:16] < "18:40"))
            if encode(old) != encode(r["tape"]):
                raise ValueError(f"Минуты изменены {symbol} {d}")
            def scan(start, end):
                return primary_tape(d, (x for x in stamps if start <= x[0][11:16] < end),
                                    start=start, end=end)
            from_ten = scan(max("10:00",h.start), h.end)
            early = scan(h.start, "10:00") if h.start < "10:00" else None
            at_nine = next((x[5] for x in stamps if x[0][11:16]=="09:00"), 0)
            result[d] = dict(early=early, at_nine=at_nine, regular=from_ten,
                             start=h.start, end=h.end, extra=from_ten["count"]-old["count"])
    return result


def context():
    with closing(readonly(ROOT/"data/markets/IMOEX2.sqlite")) as db:
        db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if (meta["market"],meta["ticker"],meta["board"]) != ("index","IMOEX2","SNDX"):
            raise ValueError("Нужен именно IMOEX2")
        candles = db.execute("""SELECT ts,open,high,low,close FROM candles WHERE timeframe='D'
            AND ts<=? ORDER BY ts""", (THROUGH+" 23:59:59",)).fetchall()
    with closing(readonly(ROOT/"data/journals/wavebook.sqlite")) as db:
        count = db.execute("""SELECT count(*) FROM observations WHERE kind='map'
            AND captured<=? AND as_of<=?""", (THROUGH+" 23:59:59", THROUGH+"T23:59:59")).fetchone()[0]
    index = {}
    for ts,op,hi,lo,cl in candles:
        d = ts[:10]
        if d in index or d > THROUGH:
            raise ValueError("Неоднозначная дата индекса")
        index[d] = cl if (op and hi and lo and cl and 0 < lo <= min(op,cl) <= max(op,cl) <= hi
                          and d != "2026-11-08") else None
    return dict(index=index, captured=count)


def calendar(source, supplements):
    days, totals = [], Counter()
    for s,rows in source.items():
        for r in rows:
            if not r["valid"]:
                continue
            d = r["date"]
            h = hours(d,primary=r["primary"],weekend=r["weekend"],
                      morning="morning_closed" not in r["events"])
            if not h:
                raise ValueError(f"Нет допуска на {d}")
            c = supplements[s].get(d,{})
            early = c.get("early")
            phase = h.phase("09:49")
            item = dict(symbol=s, day=d, session=r["code"], start=h.start, end=h.end,
                        phase_0949=phase, volume_0949=r["pre_volume"], observed_1000=bool(r["opening"]),
                        early_minutes=early["count"] if early else 0,
                        later_minutes=max(0,c.get("extra",0)))
            days.append(item)
            if h.weekend:
                totals["weekend"] += 1
                continue
            totals["primary"] += 1
            totals["no_ten"] += int(not r["opening"])
            totals["delay"] += int(d=="2024-11-07")
            totals["late_sessions"] += int(h.end=="18:55")
            totals["later_minutes"] += item["later_minutes"]
            totals["early_minutes"] += item["early_minutes"]
            if early:
                totals["early_sessions"] += 1
                totals["seen_open"] += int(h.start in early["openings"])
                totals["regular_0949"] += int(bool(r["pre_volume"]))
    return days, dict(totals)


def read():
    source, main, payments, _, proof = source_data()
    if proof != SOURCE or max(r["date"] for rows in source.values() for r in rows)>THROUGH:
        raise ValueError("Изменился источник М5")
    if not PATH.exists():
        HOME.mkdir(parents=True,exist_ok=True)
        body = dict(source=SOURCE, hours=CHANGES, context=context(),
                    tapes={s:extra_minutes(s,source[s]) for s in SYMBOLS})
        save(PATH,zlib.compress(encode(dict(body=body, proof=digest(body)))))
    data = json.loads(zlib.decompress(PATH.read_bytes()))
    b = data["body"]
    if (digest(b)!=data["proof"] or b["source"]!=SOURCE or encode(b["hours"])!=encode(CHANGES)
            or set(b["tapes"])!=set(SYMBOLS) or max(b["context"]["index"])>THROUGH):
        raise ValueError("Проверьте копию торговых сессий")
    return source, main, payments, b, data["proof"]


if __name__ == "__main__":
    source, _, _, extras, key = read()
    print(key,calendar(source,extras["tapes"])[1])
    print(len(extras["context"]["index"]),extras["context"]["captured"])
