"""H11. Серия офлайн-расчётов и адрес проверенного выпуска."""
import json
import zlib

from market_data.snapshots import ROOT, digest, encode

HOME = ROOT / "data/research/transition_20261231"
PROTOCOL = "3bb33333f0ac80e3a36c8a9e2a8fa23f2aaca3bac7edb960f984196108df3dd0"


def check():
    if digest((ROOT/"docs/TRANSITION_PROTOCOL.md").read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменён протокол H11")


def store(name, data, verify=False):
    check()
    HOME.mkdir(parents=True, exist_ok=True)
    contents = dict(data, protocol=PROTOCOL)
    raw = encode(contents)
    key = digest(contents)
    path = HOME/(name + ".z")
    if not verify:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(zlib.compress(raw, 4))
        temporary.replace(path)
    if zlib.decompress(path.read_bytes()) != raw:
        raise ValueError("Отличается расчёт " + name)
    print(name, key, len(raw), flush=True)


def read(name, expected):
    check()
    data = json.loads(zlib.decompress((HOME/(name+".z")).read_bytes()))
    if digest(data) != expected or data["protocol"] != PROTOCOL:
        raise ValueError("Другой срез H11 " + name)
    return data
