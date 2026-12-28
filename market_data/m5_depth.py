"""Замороженная история М5. Открытия и первые достижения минимумов для проверки длинной позиции."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import gcd
import zlib

from market_data.m5_iss import Archive, FROM, HOME as PREVIOUS, PRICES, SYMBOLS, THROUGH, extract
from market_data.snapshots import ROOT, digest, encode, now, readonly
from research.m1 import save
from research.m5_history import dates_for, local_snapshot, corporate

HOME = ROOT / "data" / "research" / "m5_seven_20261228"
ACCEPTED = "ac0657808ecc14e42fe9c6912e83e9947682b2634731ac4a2a83bbea15dbefdf"
SCALE = 10000


def primary_tape(day, records, *, start="10:00", end="18:40"):
    """Для любого фиксированного стопа первое касание бывает только при новом минимуме."""
    grid = lot = count = 0
    lows, openings = [], {}
    last, floor = None, None
    for stamp, op, hi, lo, cl, volume, value in records:
        tag = stamp[11:16]
        if stamp[:10] != day or not start <= tag < end or stamp[16:] != ":00" or (last and tag <= last):
            raise ValueError(f"Нарушен порядок минут {day}")
        if not (0 < lo <= min(op,cl) <= max(op,cl) <= hi and volume > 0 and int(volume) == volume and value > 0):
            raise ValueError(f"Не подтверждена минута {stamp}")
        values = [round(x*SCALE) for x in (op,hi,lo,cl)]
        if any(abs(q/SCALE-x) > 1e-7 for q,x in zip(values,(op,hi,lo,cl))):
            raise ValueError("Нужна большая точность цены")
        count += 1
        grid = gcd(grid, *values)
        lot = gcd(lot, int(volume))
        if tag in (start,"10:00","10:15"):
            openings[tag] = [values[0], int(volume)]
        if floor is None or lo < floor:
            floor = lo
            lows.append([tag, values[0], values[2], int(volume)])
        last = tag
    return dict(count=count, step=grid, unit=lot, lows=lows, openings=openings, last=last)


def freeze(symbol, home=HOME, *, late=False):
    old = json.loads((PREVIOUS / ACCEPTED / "report.json").read_bytes())
    local = local_snapshot(symbol)
    if digest(old) != ACCEPTED or local["proof"] != old["history"]["sources"][symbol]:
        raise ValueError("Нужна принятая версия М5")
    path = home / "depth" / (symbol + ".json.z")
    delay = home / "depth" / (symbol + ".late.z")
    if not path.exists() or (late and not delay.exists()):
        saved = json.loads(zlib.decompress(path.read_bytes())) if path.exists() else None
        after = {}
        issue = extract(Archive(PREVIOUS/"iss", offline=True), symbol)
        actions = [e for e in corporate() if e["symbol"] == symbol]
        daily = dates_for(symbol, local["data"], issue, actions)
        replacements = defaultdict(list)
        for ts, row in sorted({**issue["check"], **issue["tail"]}.items()):
            replacements[ts[:10]]  # Отдельная дата и при отсутствии минут внутри торгового периода.
            if "10:00" <= ts[11:16] <= "18:39":
                replacements[ts[:10]].append((ts, *(row[k] for k in PRICES)))
        with closing(readonly(ROOT / "data" / "markets" / (symbol + ".sqlite"))) as db:
            db.execute("BEGIN")
            meta = dict(db.execute("SELECT key,value FROM meta"))
            if (meta["ticker"],meta["engine"],meta["market"],meta["board"]) != (symbol,"stock","shares","TQBR"):
                raise ValueError("Другой инструмент")
            for r in daily:
                if not r["primary"]:
                    continue
                day = r["date"]
                records = replacements.get(day)
                if records is None:
                    records = db.execute("""SELECT ts,open,high,low,close,volume,value FROM candles
                        WHERE timeframe='1M' AND ts BETWEEN ? AND ? ORDER BY ts""",
                        (day+" 10:00:00",day+" 18:39:00"))
                records = list(records)
                tape = primary_tape(day, records)
                after[day] = primary_tape(day, (x for x in records if x[0][11:16] >= "10:15"))["lows"]
                actual = tape["openings"].get("10:00",[None])[0]
                if (tape["count"] != r["minutes"] or (actual/SCALE if actual else None) != r["opening"]):
                    raise ValueError(f"Расхождение с принятым отчётом {day} {symbol}")
                r["tape"] = tape
        data = dict(symbol=symbol, report=ACCEPTED, at=saved["data"]["at"] if saved else now().isoformat(), rows=daily)
        path.parent.mkdir(exist_ok=True,parents=True)
        save(path, zlib.compress(encode(dict(data=data, proof=digest(data)))))
        save(delay, zlib.compress(encode(dict(lows=after, proof=digest([digest(data),after])))))
    payload = json.loads(zlib.decompress(path.read_bytes()))
    data = payload["data"]
    if (digest(data) != payload["proof"] or data["symbol"] != symbol or data["report"] != ACCEPTED or
            any(not FROM <= q["date"] <= THROUGH for q in data["rows"])):
        raise ValueError("Повреждена копия минут")
    if late:
        extra = json.loads(zlib.decompress(delay.read_bytes()))
        if digest([payload["proof"],extra["lows"]]) != extra["proof"]:
            raise ValueError("Расхождение защиты с 10:15")
        return extra
    return payload


if __name__ == "__main__":
    for name in SYMBOLS:
        freeze(name,late=True)
        snapshot = freeze(name)
        bars = [r["tape"] for r in snapshot["data"]["rows"] if r["primary"]]
        print(name, sum(b["count"] for b in bars), Counter((b["unit"], b["step"]) for b in bars).most_common(9),
              flush=True)
