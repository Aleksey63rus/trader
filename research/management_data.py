"""H6. Общие входы H5-A и сверка исходных объёмов в час открытия."""
import json
import zlib

from market_data.m5_iss import Archive, rows
from market_data.snapshots import ROOT, digest, encode
from research import adaptive_data, adaptive_study, fractal_hours, fractal_publish
from research.m1 import save

HOME = ROOT / "data/research/management_20261230"
DOC = ROOT / "docs/MANAGEMENT_PROTOCOL.md"
PROTOCOL = "d4b51c8af2fadab37cb7542b469f7215c26b010f72affe409e87bb45499f9efb"
ROUTE = "engines/stock/markets/index/boards/SNDX/securities/IMOEX/candles.json"


def check():
    if digest(DOC.read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменён протокол H6")


def panel():
    check()
    data = json.loads(zlib.decompress((adaptive_data.HOME / "engine.z").read_bytes()))
    if digest(data) != adaptive_study.SOURCE:
        raise ValueError("Другие сигналы H5-A")
    return data


def benchmark():
    source = Archive(adaptive_data.HOME / "iss", offline=True)
    index = {}
    for start in range(0, 4500, 500):
        batch = rows(source.get(ROUTE, interval=24, start=start,
                     **{"from": "2016-09-01", "till": "2026-12-26"}), "candles")
        if not batch:
            break
        for row in batch:
            d = row["begin"][:10]
            if d in index or row["close"] <= 0:
                raise ValueError("Неверная дата индекса")
            index[d] = row["close"]
    if digest(source.requests) != "e00f7868f2fc9fa6727a1a3bf83d23634cf6dcb2c4113d93bedd1db6ae724e72":
        raise ValueError("Другая версия IMOEX")
    return index


def build():
    data = panel()
    old = fractal_publish.load("wide.z", fractal_publish.WIDE)
    _, tape, _ = fractal_hours.prepare()
    if tape.proof != old["proof"]:
        raise ValueError("Изменились часовые бары")
    volumes = {}
    for case in data["cases"]:
        s, d = case["symbol"], case["start"]
        if (list(map(list, tape.rows(s,d))) != data["streams"][s][d]["bars"]
                or tape.volumes[s,d] * .1 < case["quantity"]):
            raise ValueError("Не сходится лента " + case["id"])
        volumes[case["id"]] = tape.volumes[s,d]
    index = benchmark()
    body = dict(protocol=PROTOCOL, source=adaptive_study.SOURCE, volumes=volumes, index=index)
    HOME.mkdir(parents=True, exist_ok=True)
    save(HOME/"inputs.json", encode(body))
    print(digest(body), len(volumes), len(index))


if __name__ == "__main__":
    build()


INPUTS = "ca833956aa0b987314b69fa88e38b774578acb90b15488aaf05b9b950632a1e0"


def inputs():
    check()
    config = json.loads((HOME/"inputs.json").read_bytes())
    if digest(config) != INPUTS or config["protocol"] != PROTOCOL:
        raise ValueError("Несовместимые входы H6")
    return config
