"""Неизменяемые записи рабочего наблюдения и Replay. Источник строк — только сервер."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import zlib

import pandas as pd

from analysis.data_fingerprint import data_slice_id
from analysis.market_periods import moscow_now
from .logic import FRAMES, closes, digest, encode, outcome, starts

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "journals" / "wavebook.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS observations(
    seq INTEGER PRIMARY KEY, symbol TEXT NOT NULL, kind TEXT NOT NULL,
    as_of TEXT NOT NULL, captured TEXT NOT NULL, revision TEXT NOT NULL,
    fingerprint TEXT NOT NULL, checksum TEXT NOT NULL, body BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS by_symbol ON observations(symbol, kind, revision, as_of, seq);
"""


def unpack(row):
    try:
        book = json.loads(zlib.decompress(row["body"]))
    except (zlib.error, ValueError) as exc:
        raise ValueError("Повреждена запись журнала") from exc
    if (digest(book) != row["checksum"] or book["symbol"] != row["symbol"]
            or book["mode"] != row["kind"] or book["asOf"] != row["as_of"]
            or book["revision"] != row["revision"] or book["fingerprint"] != row["fingerprint"]
            or book["captured"] != row["captured"]):
        raise ValueError("Нарушена целостность записи")
    return {**book, "seq": row["seq"]}


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def get(path, symbol, seq):
    with closing(connect(path)) as conn:
        row = conn.execute("SELECT * FROM observations WHERE symbol=? AND seq=?", (symbol, seq)).fetchone()
        if row is None:
            raise KeyError(seq)
        return unpack(row)


def entries(path, symbol, limit=100):
    with closing(connect(path)) as conn:
        rows = conn.execute("""SELECT seq,kind,as_of,captured,fingerprint,revision FROM observations
                               WHERE symbol=? ORDER BY seq DESC LIMIT ?""", (symbol, limit))
        return [dict(r) for r in rows]


def prefix_unchanged(old, frame):
    if not old or not old["bars"] or frame is None or old["bars"] > len(frame):
        return False
    return data_slice_id(frame.iloc[:old["bars"]]) == old["slice"]


def change(old, now, continuous):
    if not old:
        return "first", "Первое наблюдение этого режима и версии"
    if not continuous:
        return "revision", "Изменился исходный ряд или отсутствует сопоставимый период"
    if not now["models"]:
        return "absent", "Действующей модели в пределах поиска нет"
    if not old["models"]:
        return "appeared", "Впервые найдена допустимая разметка в этом сравнении"
    a, b = old["models"][0], now["models"][0]
    if a["id"] == b["id"]:
        if (a["complete"], a["proven"], a["verdict"]) != (b["complete"], b["proven"], b["verdict"]):
            return "status", "У прежних опор изменился статус проверки"
        return "same", "Основной счёт и его статус сохранились"
    if any(m["id"] == a["id"] for m in now["models"][1:]):
        return "rank", "Прежний лидер остался среди запасных вариантов"
    if any(m["id"] == a["id"] for m in now["alternatives"]):
        return "outside", "Прежний счёт прошёл проверку, но вышел из тройки"
    if b["points"][-1]["available"] > old["closed"]:
        return "pivot", "Сменились опоры, добавился новый подтверждённый экстремум"
    return "different", "Прежнего лидера нет в проверенной выборке. Причина отмены не доказана"


def advance(old, layer, frame, observed, live):
    """Переносим первые условия, включая исчезнувшие из тройки ещё открытые пути."""
    same_source = prefix_unchanged(old, frame)
    code, reason = change(old, layer, same_source)
    ledger = deepcopy(old["episodes"]) if same_source else []
    for item in ledger:
        if item["state"] == "pending":
            state, stamp = outcome(frame, item)
            if stamp:
                idx = int(frame.index.get_loc(pd.Timestamp(item["formedBar"])))
                # Точная последовательность внутри уже начавшейся при записи свечи неизвестна.
                if live and idx + 1 < len(frame):
                    following = frame.index[idx+1]
                    if (starts(following, layer["tf"]) < pd.Timestamp(item["firstSeen"])
                            and stamp == str(closes(frame, idx+1, layer["tf"]))):
                        state = "ambiguous"
            item["state"], item["ended"] = state, stamp
        item["visible"] = False
    for q in layer["paths"]:
        previous = next((e for e in ledger if q["event"] in e["events"]
                         or not set(e["models"]).isdisjoint(q["models"])), None)
        if previous is not None:
            if not previous["visible"] and previous["lastSeen"] != observed:
                previous["observations"] += 1
            previous["visible"] = True
            previous["lastSeen"] = observed
            previous["events"] = list(dict.fromkeys([*previous["events"], q["event"]]))
            previous["models"] = list(dict.fromkeys([*previous["models"], *q["models"]]))
            q["original"] = previous["event"]
            q["state"] = previous["state"]
            continue
        q["original"], q["state"] = q["event"], "pending"
        ledger.append({**deepcopy(q), "events": [q["event"]], "firstSeen": observed, "lastSeen": observed, "visible": True,
                       "observations": 1, "ended": None})
    prev = old["models"][0] if old and old["models"] else None
    detected = dict(old.get("detected", {})) if same_source else {}
    for m in layer["models"] + layer["alternatives"]:
        for point in m["points"]:
            tag = digest([point["time"], point["price"], point["kind"]])
            point["firstSeen"] = detected.setdefault(tag, observed)
    layer["detected"] = detected
    if prev and code not in ("same", "revision", "status"):
        ended = next((e for e in ledger if prev["id"] in e["models"] and e["state"] == "invalidated"), None)
        if ended:
            code, reason = "invalidated", "Сработала исходная отмена пути прежнего лидера " + ended["ended"]
    layer["episodes"] = ledger
    layer["change"] = {"kind": code, "reason": reason, "previous": prev["name"] if prev else None,
                       "streak": old["change"]["streak"] + 1 if code == "same" else int(bool(layer["models"]))}


def record(path, book, frames):
    if digest({k: v for k, v in book.items() if k != "fingerprint"}) != book["fingerprint"]:
        raise ValueError("Снимок был изменён")
    for tf, layer in book["layers"].items():
        if layer["bars"] and (len(frames[tf]) != layer["bars"] or not prefix_unchanged(layer, frames[tf])):
            raise ValueError("Запись не совпадает со свечами")
    with closing(connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        # Для Replay берём только записи той же или более ранней даты. Рабочий журнал
        # хранит фактически увиденную последовательность, даже при исправлении данных.
        live = book["mode"] == "map"
        # Дата без времени означает конец дня, он недоступен при внутридневном Replay.
        prev = conn.execute("""WITH series AS (
            SELECT *, CASE WHEN length(as_of)=10 THEN as_of||'T23:59:59' ELSE as_of END AS cutoff
            FROM observations WHERE symbol=? AND kind=? AND revision=?
            ) SELECT * FROM series WHERE ? OR cutoff<=?
            ORDER BY CASE WHEN ? THEN seq ELSE cutoff END DESC, seq DESC LIMIT 1""",
            (book["symbol"], book["mode"], book["revision"], live,
             book["asOf"] + ("T23:59:59" if len(book["asOf"]) == 10 else ""), live)).fetchone()
        old = unpack(prev) if prev else None
        if old and old["fingerprint"] == book["fingerprint"]:
            conn.rollback()
            return old
        data = deepcopy(book)
        data["captured"] = str(moscow_now())
        data["previous"] = old["seq"] if old else None
        for tf in FRAMES:
            advance(old["layers"][tf] if old else None, data["layers"][tf], frames[tf],
                    data["captured"] if live else data["asOf"], live)
        cursor = conn.execute("""INSERT INTO observations
            (symbol,kind,as_of,captured,revision,fingerprint,checksum,body) VALUES(?,?,?,?,?,?,?,?)""",
            (data["symbol"], data["mode"], data["asOf"], data["captured"], data["revision"],
             data["fingerprint"], digest(data), zlib.compress(encode(data))))
        conn.commit()
        return {**data, "seq": cursor.lastrowid}
