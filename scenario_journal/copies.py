"""Локальные копии М2. Восстановление создаёт отдельную базу и не заменяет рабочий файл."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from market_data.snapshots import checksum, encode, now, readonly
from .ledger import DEFAULT_HOME, Damaged, audit, verify_schema

NAME = re.compile(r"^m2-\d{8}-\d{6}-[a-f0-9]{12}\.sqlite$")


def _copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(readonly(source)) as src:
        verify_schema(src)
        with destination.open("xb"):
            pass
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)
    return audit(destination)


def folder(path):
    return path.parent / "backups" / path.stem


def backup(path):
    if not path.is_file():
        raise FileNotFoundError("Пока нет записей")
    name = f"m2-{now():%Y%m%d-%H%M%S}-{uuid4().hex[:12]}.sqlite"
    target = folder(path) / name
    result = _copy(path, target)
    info = {**result, "file": name, "at": now().isoformat(), "sha256": checksum(target)}
    with target.with_suffix(".json").open("xb") as fp:
        fp.write(encode(info))
    return info


def copies(path):
    return [item.name for item in sorted(folder(path).glob("*.sqlite"), reverse=True)
            if NAME.fullmatch(item.name) and item.with_suffix(".json").is_file()]


def restore(path, name, target=None):
    if not NAME.fullmatch(name):
        raise ValueError("Некорректное имя копии")
    source = folder(path) / name
    if source.is_symlink() or source.with_suffix(".json").is_symlink():
        raise ValueError("Нужен обычный локальный файл")
    info = json.loads(source.with_suffix(".json").read_bytes())
    if info.get("file") != name or info.get("sha256") != checksum(source):
        raise Damaged("Содержимое резервной копии изменилось")
    result = audit(source)
    if any(info.get(k) != v for k, v in result.items()):
        raise Damaged("Контрольная сумма журнала не совпала")
    if target is None:
        target = path.parent / "restored" / path.stem / (uuid4().hex + ".sqlite")
    if any(Path(str(target) + suffix).exists() for suffix in ("-journal", "-shm", "-wal")):
        raise FileExistsError("Дополнительные файлы базы уже существуют")
    restored = _copy(source, target)
    if restored != result:
        raise Damaged("Содержимое восстановленной базы не совпало с копией")
    return {**restored, "file": target.name, "source": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, default=DEFAULT_HOME / "book.sqlite")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backup", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--restore", metavar="COPY")
    parser.add_argument("--to", type=Path)
    args = parser.parse_args()
    if args.restore:
        if not args.to:
            parser.error("Укажите новый файл через --to")
        result = restore(args.journal, args.restore, args.to)
    else:
        result = backup(args.journal) if args.backup else audit(args.journal)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
