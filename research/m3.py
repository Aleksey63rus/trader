"""Офлайн-проверка М3. Только состояния правил, без учёта сделок и денег."""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from market_data.snapshots import HOME, ROOT, checksum, digest, encode, local, verify
from research.m1 import save, table
from trend_models.examples import checks
from trend_models.rules import MODELS, START, STOCKS, timeline
from trend_models.service import overview, published, read_book

OUTPUT = ROOT / "data/research/m3_20261227"


def reference(rows):
    """Независимый расчёт. Для SMA сравниваем суммы в целых копейках."""
    def cents(x):
        value = Decimal(str(x)) * 100
        if value != int(value):
            raise ValueError("Ручная сверка рассчитана на цены в копейках")
        return int(value)

    close, high, low = [], [], []
    active = [False] * 3
    for bar in rows:
        if not bar["valid"] or bar["gap_before"] or not bar["sessions"]:
            raise ValueError("Для проверки непрерывного ряда требуется сверка пропуска")
        current = cents(bar["close"])
        mom = current > close[-126] if len(close) >= 126 else None
        close.append(current)
        average = 4 * sum(close[-50:]) > sum(close[-200:]) if len(close) >= 200 else None
        channel = None
        if len(high) >= 20:
            if active[2]:
                channel = current >= min(low[-10:])
            else:
                channel = current > max(high[-20:])
        high.append(cents(bar["high"]))
        low.append(cents(bar["low"]))
        line = []
        for i, flag in enumerate((mom, average, channel)):
            if flag is None:
                line.append("unknown")
            else:
                line.append({(False, False): "flat", (False, True): "enter",
                             (True, True): "hold", (True, False): "exit"}[active[i], flag])
                active[i] = flag
        yield line


def check_series(report, book):
    total = 0
    for symbol in STOCKS:
        data = book["symbols"][symbol]
        source = [bar for bar in data["rows"] if bar["date"] >= START]
        daily = report["stocks"][symbol]["history"]
        altered = [dict(x, open=900, high=999, low=800, close=990) for x in source]
        for i, (item, expected) in enumerate(zip(daily, reference(source), strict=True)):
            actual = [item["models"][name]["state"] for name in MODELS]
            if actual != expected or item["day"] != source[i]["date"]:
                raise ValueError(f"Расхождение при сверке {symbol} {item['day']}")
            until = i + 1
            prefix = timeline(source[:until])
            if prefix != daily[:until]:
                raise ValueError(f"Добавление будущих свечей изменило {symbol} {item['day']}")
            changed = timeline(source[:until]+altered[until:])
            if changed[:until] != prefix:
                raise ValueError(f"Будущая цена повлияла на {symbol} {item['day']}")
            total += 1
        print(symbol, report["stocks"][symbol]["counts"], flush=True)
    if not total:
        raise ValueError("Нет проверяемых строк")
    return {"states": total * len(MODELS), "prefixes": total, "errors": 0}


def render(bundle):
    web = ROOT / "web"
    env = Environment(loader=FileSystemLoader(web / "templates"), autoescape=True)
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "allow_nan": False, "separators": (",", ":")}
    page = env.from_string("""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Investor · Сравнение стратегий М3</title><style>
:root{color-scheme:dark}body{background:#0b1220;margin:0}main{max-width:1380px;margin:auto;padding:14px}
{{ css|safe }}</style></head><body><main>{% include 'trends.html' %}</main>
<script type="application/json" id="m3archive">{{ bundle|tojson }}</script>
<script>{{ js|safe }}</script></body></html>""")
    return page.render(bundle=bundle, css=(web/"static/trends.css").read_text(encoding="utf8"),
                       js=(web/"static/trends.js").read_text(encoding="utf8"))


def build(home=HOME, output=OUTPUT):
    examples = checks()
    if not all(row["ok"] for row in examples):
        raise ValueError("Ручные ответы не совпали")
    folder = published(home)
    manifest = verify(folder)
    def clock():
        return local(manifest["observed"])
    report = overview(home, clock=clock)
    book = read_book(home, None, clock)
    if {report["snapshot"], book["snapshot"]} != {folder.name}:
        raise ValueError("Смена снимка во время проверки")
    audit = check_series(report, book)
    bundle = {"report": report, "examples": examples, "audit": audit}
    html = render(bundle).encode("utf8")
    key = digest([bundle, digest(html.decode("utf8"))])
    dest = output / key
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "index.html", html)
    save(dest / "report.json", encode(bundle))
    for s in STOCKS:
        rows = []
        for item in report["stocks"][s]["history"]:
            line = {k:item[k] for k in ("day", "closed_at", "valid_until", "trade_day", "close")}
            for k, signal in item["models"].items():
                for field in ("state", "since", "entry_expires", "reason", "features"):
                    line[f"{k}_{field}"] = signal[field]
            rows.append({**line, "comparison": item["group"]["status"], "entries": item["group"]["entries"],
                         "groups": item["group"]["groups"], "version": report["version"],
                         "snapshot": report["snapshot"], "mode": "reconstruction"})
        table(dest / f"{s}.csv", rows)
    save(dest / "checksums.json", encode({name: checksum(dest / name)
                                          for name in ("report.json", "index.html", "SBER.csv", "GAZP.csv")}))
    print(audit, dest / "index.html")
    return dest


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=OUTPUT)
    build(output=args.parse_args().output)
