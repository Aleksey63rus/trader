"""Снимок трёх баз рынка. Время наблюдения не выводится из даты свечи."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from market_sessions.calendar import DEFAULT_EVIDENCE

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "data" / "m1"
SYMBOLS = ("SBER", "GAZP", "IMOEX2")
VERSION = "moex-m1-v1"
MSK = timezone(timedelta(hours=3))


def now():
    return datetime.now(MSK).replace(tzinfo=None)


def local(value):
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo:
        return stamp.astimezone(MSK).replace(tzinfo=None)
    return stamp


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(encode(data)).hexdigest()


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


def metadata(conn, symbol):
    meta = dict(conn.execute("SELECT key,value FROM meta"))
    index = symbol == "IMOEX2"
    keys = ("ticker", "engine", "market", "board")
    expected = (symbol, "stock", "index" if index else "shares", "SNDX" if index else "TQBR")
    if symbol not in SYMBOLS or tuple(meta.get(k) for k in keys) != expected:
        raise ValueError(f"Подмена инструмента или режима {symbol}")
    return meta


def capture(home=HOME, markets=ROOT / "data" / "markets", *, clock=now, reference=None,
            evidence=Path(__file__).with_name("evidence.json")):
    """Публикуем только полную копию. Во время чтения все три транзакции открыты."""
    from contextlib import ExitStack

    base = home / "snapshots"
    stage = base / (".collect-" + uuid4().hex)
    stage.mkdir(parents=True)
    files = {}
    with ExitStack() as stack:
        conns = {}
        for symbol in SYMBOLS:
            source = stack.enter_context(closing(readonly(markets / (symbol + ".sqlite"))))
            source.execute("BEGIN")
            metadata(source, symbol)
            conns[symbol] = source
        started = clock()
        for symbol, source in conns.items():
            dest = stage / (symbol + ".sqlite")
            with closing(sqlite3.connect(dest)) as out:
                source.backup(out)
                out.execute("PRAGMA journal_mode=DELETE")
                if out.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError(f"Ошибка копирования {symbol}")
                metadata(out, symbol)
            files[dest.name] = checksum(dest)
    calendar = stage / "calendar.json"
    calendar.write_bytes(DEFAULT_EVIDENCE.read_bytes())
    files[calendar.name] = checksum(calendar)
    if reference is not None:
        raw = reference.read_bytes()
        data = json.loads(raw)
        if (digest(data) != reference.stem or set(data["symbols"]) != set(SYMBOLS)
                or local(data["observed"]) > started):
            raise ValueError("Справочные данные отсутствуют на момент фиксации")
        (stage / "iss.json").write_bytes(raw)
        (stage / "events.json").write_bytes(encode(json.loads(evidence.read_bytes())))
        for name in ("iss.json", "events.json"):
            files[name] = checksum(stage / name)
    manifest = {"version": VERSION, "timezone": "Europe/Moscow", "files": files,
                "started": started.isoformat(), "observed": clock().isoformat()}
    key = digest(manifest)
    (stage / "manifest.json").write_bytes(encode(manifest))
    stage.rename(base / key)
    return base / key


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    expected = {"calendar.json", *(s + ".sqlite" for s in SYMBOLS)}
    if "iss.json" in manifest["files"]:
        expected.update({"events.json", "iss.json"})
    if (digest(manifest) != folder.name or set(manifest["files"]) != expected
            or manifest["version"] != VERSION or local(manifest["observed"]) < local(manifest["started"])):
        raise ValueError("Неверный паспорт снимка")
    for name, expected_hash in manifest["files"].items():
        path = folder / name
        if checksum(path) != expected_hash or Path(str(path) + "-wal").exists():
            raise ValueError(f"Изменён файл снимка {name}")
    return manifest


def select_snapshot(home, at, *, reconstruct=False, require_reference=True):
    """Архив использует только уже снятые версии. До первого снимка разрешён явный Replay."""
    cutoff = local(at)
    options = []
    for path in (home / "snapshots").glob("*/manifest.json"):
        if path.parent.name.startswith("."):
            continue
        info = json.loads(path.read_bytes())
        if path.parent.name != digest(info):
            raise ValueError("Изменён паспорт снимка")
        if require_reference and "iss.json" not in info["files"]:
            continue
        options.append((local(info["observed"]), path.parent))
    options.sort()
    known = [item for item in options if item[0] <= cutoff]
    if not known and not (options and reconstruct):
        raise LookupError("К этому моменту нет фактического снимка")
    folder = (known[-1] if known else options[0])[1]
    return folder, verify(folder), not known
