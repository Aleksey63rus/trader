"""Контрольные точки на закрытиях. Состояние восстанавливается с локального диска."""
from __future__ import annotations

import json
from pathlib import Path
import re
from uuid import uuid4

from backtesting.portfolio import Day, Scenario, VERSION, simulate
from market_data.snapshots import digest, encode


def pack(case: Scenario, days: list[Day]) -> dict:
    return dict(version=VERSION, case=case.model_dump(mode="json"),
                days=[day.model_dump(mode="json") for day in days])


def save_point(home: Path, case: Scenario, days: list[Day]) -> str:
    if not days:
        raise ValueError("Нет закрытой сессии")
    data = pack(case, days)
    key = digest(data)
    home.mkdir(parents=True, exist_ok=True)
    path = home / (key + ".json")
    blob = encode(data)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError("Повреждена существующая контрольная точка")
        return key
    temp = home / (uuid4().hex + ".tmp")
    try:
        temp.write_bytes(blob)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return key


def resume(home: Path, key: str) -> dict:
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Неверный код точки")
    path = home / (key + ".json")
    if not path.is_file():
        raise ValueError("Точка не найдена на этом компьютере")
    data = json.loads(path.read_bytes())
    if digest(data) != key or data["version"] != VERSION:
        raise ValueError("Неверная версия или контрольная сумма точки")
    case = Scenario.model_validate(data["case"])
    last = Day.model_validate(data["days"][-1])
    if case.sessions[len(data["days"]) - 1].opens.date() != last.day:
        raise ValueError("Контрольная точка не соответствует календарю")
    length = len(data["days"])
    data["days"].extend(x.model_dump(mode="json") for x in simulate(case, previous=last))
    return dict(data, restored=length, proof=digest(data))
