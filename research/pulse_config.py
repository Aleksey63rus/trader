"""H12. Серия офлайн-расчётов и адрес проверенного выпуска."""
import json
import zlib

from market_data.snapshots import ROOT, digest, encode

HOME = ROOT / "data/research/pulse_20270101"
PROTOCOL = "9d6c95734d1688988c51e873c12682c6415cbfc7a32f8c1137ae95554a9c6c9d"


def check():
    if digest((ROOT/"docs/PULSE_PROTOCOL.md").read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменён протокол H12")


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
        raise ValueError("Другой срез H12 " + name)
    return data
