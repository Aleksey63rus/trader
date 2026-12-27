"""Локальный добавочный журнал М2. Отдельная схема без миграции прежнего архива."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from market_data.snapshots import HOME, digest, encode, now
from .contracts import Command
from .workflow import Conflict, next_event, snapshot, summary

APP_ID = 0x49564A32
VERSION = 1
DEFAULT_HOME = HOME.parent / "journals" / "m2"
TABLES = {
    "events": """CREATE TABLE events(
        seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, stream TEXT NOT NULL,
        previous TEXT UNIQUE REFERENCES events(id), saved_at TEXT NOT NULL,
        kind TEXT NOT NULL, origin TEXT NOT NULL, body TEXT NOT NULL,
        natural_key TEXT NOT NULL UNIQUE, checksum TEXT NOT NULL, overview TEXT NOT NULL)""",
    "jobs": """CREATE TABLE jobs(
        job TEXT PRIMARY KEY, intent TEXT NOT NULL, event TEXT NOT NULL REFERENCES events(id))""",
}
DDL = {**TABLES, "by_stream": "CREATE INDEX by_stream ON events(stream,seq)"}
for table in TABLES:
    for op in ("update", "delete"):
        name = f"{table}_no_{op}"
        DDL[name] = (f"CREATE TRIGGER {name} BEFORE {op.upper()} ON {table} "
                     "BEGIN SELECT RAISE(ABORT, 'immutable journal'); END")


class Damaged(ValueError):
    """Базу нельзя использовать без проверки."""


def verify_schema(conn):
    schema = dict(conn.execute("SELECT name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    if (conn.execute("PRAGMA application_id").fetchone()[0] != APP_ID
            or conn.execute("PRAGMA user_version").fetchone()[0] != VERSION or schema != DDL):
        raise Damaged("Не совпали схема или версия журнала М2")


@contextmanager
def database(path: Path, *, write=False):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "rwc" if write else "ro"
    url = path.resolve().as_uri() + "?mode=" + mode
    with closing(sqlite3.connect(url, uri=True, timeout=25)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA recursive_triggers=ON")
        with conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if (write and conn.execute("PRAGMA application_id").fetchone()[0] == 0
                    and not conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                    and conn.execute("PRAGMA user_version").fetchone()[0] == 0):
                conn.execute(f"PRAGMA application_id={APP_ID}")
                conn.execute(f"PRAGMA user_version={VERSION}")
                for statement in DDL.values():
                    conn.execute(statement)
            verify_schema(conn)
            yield conn


def _checksum(row, previous):
    return digest({"row": row, "previous_checksum": previous})


def _decode(stored, previous):
    row = dict(stored)
    checksum = row.pop("checksum")
    if _checksum(row, previous) != checksum:
        raise Damaged("Нарушена целостность цепочки журнала")
    row.pop("overview")
    row.pop("natural_key")
    row["body"] = json.loads(row["body"])
    return row


def _read(conn, stream, through=None):
    rows = []
    previous = None
    for stored in conn.execute("SELECT * FROM events WHERE stream=? ORDER BY seq", (stream,)):
        row = _decode(stored, previous)
        if ((not rows and (row["id"] != stream or row["previous"] is not None))
                or (rows and row["previous"] != rows[-1]["id"])):
            raise Damaged("Неверные ссылки между записями")
        rows.append(row)
        previous = stored["checksum"]
        if through == row["id"]:
            break
    if not rows or (through and rows[-1]["id"] != through):
        raise KeyError(stream)
    return rows


def history(path, stream, *, through=None):
    if not path.is_file():
        raise KeyError(stream)
    with database(path) as conn:
        rows = _read(conn, stream, through)
    return {"summary": summary(rows), "events": rows}


def catalog(path):
    if not path.is_file():
        return []
    with database(path) as conn:
        return [json.loads(row[0]) for row in conn.execute(
            "SELECT overview FROM events WHERE seq IN (SELECT max(seq) FROM events GROUP BY stream) ORDER BY seq DESC")]


def _retry(conn, job, intent):
    saved = conn.execute("SELECT * FROM jobs WHERE job=?", (job,)).fetchone()
    if not saved:
        return None
    if saved["intent"] != intent:
        raise Conflict("Повтор задания с другим содержимым")
    stream = conn.execute("SELECT stream FROM events WHERE id=?", (saved["event"],)).fetchone()
    if not stream:
        raise Damaged("Не найдена запись задания")
    _read(conn, stream[0], saved["event"])
    return {"stream": stream[0], "id": saved["event"], "duplicate": True}


def _parents(conn, previous):
    if not previous:
        return []
    old = conn.execute("SELECT stream FROM events WHERE id=?", (previous,)).fetchone()
    if not old:
        raise KeyError(previous)
    rows = _read(conn, old[0])
    if rows[-1]["id"] != previous:
        raise Conflict("История изменилась. Откройте последнюю версию")
    return rows


def _links(conn, command, rows):
    body = command.body
    if body.kind == "issue" and body.experiment:
        exp = _read(conn, body.experiment)
        if exp[0]["kind"] != "experiment" or body.data.symbol not in exp[0]["body"]["symbols"]:
            raise Conflict("Проверьте состав эксперимента")
        return exp[-1]["id"]
    if body.kind == "execution":
        for other in conn.execute("SELECT stream,body FROM events WHERE kind='execution'"):
            if other["stream"] != rows[0]["stream"] and json.loads(other["body"])["reference"] == body.reference:
                raise Conflict("Это исполнение уже связано с другой карточкой")
    return None


def submit(path: Path, command: Command, *, home=HOME, clock=now, validate_input=None):
    intent = digest(command.model_dump(mode="json", exclude={"job"}))
    if command.body.kind == "issue" and path.is_file():
        with database(path, write=True) as conn:
            old = _retry(conn, command.job, intent)
            if old:
                return old
    # Чтение М1 может занять несколько секунд. Журнал в это время остаётся свободным.
    body = command.body
    data = snapshot(home, body.data, clock()) if body.kind == "issue" else None
    if validate_input is not None:
        validate_input(data)
    natural = digest([intent, data["snapshot"] if data else None])
    with database(path, write=True) as conn:
        old = _retry(conn, command.job, intent)
        if old:
            return old
        same = conn.execute("SELECT stream,id FROM events WHERE natural_key=?", (natural,)).fetchone()
        if same:
            _read(conn, same["stream"], same["id"])
            conn.execute("INSERT INTO jobs VALUES(?,?,?)", (command.job, intent, same["id"]))
            return {**dict(same), "duplicate": True}
        rows = _parents(conn, command.previous)
        link = _links(conn, command, rows)
        event_id = uuid4().hex
        stream = rows[0]["stream"] if rows else event_id
        when = clock()
        if rows and rows[-1]["saved_at"] > when.isoformat():
            raise Conflict("Проверьте системное время")
        origin, payload = next_event(body, rows, data, event_id, when)
        if link:
            payload["experiment_version"] = link
        seq = conn.execute("SELECT coalesce(max(seq),0)+1 FROM events").fetchone()[0]
        row = {"id": event_id, "seq": seq, "stream": stream, "previous": command.previous,
               "kind": body.kind, "saved_at": when.isoformat(), "origin": origin, "body": payload}
        overview = summary([*rows, row])
        record = {**row, "body": encode(payload).decode(), "natural_key": natural,
                  "overview": encode(overview).decode()}
        prior = conn.execute("SELECT checksum FROM events WHERE id=?", (command.previous,)).fetchone()
        record["checksum"] = _checksum(record, prior[0] if prior else None)
        conn.execute("""INSERT INTO events(seq,id,stream,previous,saved_at,kind,origin,body,natural_key,checksum,overview)
                        VALUES(:seq,:id,:stream,:previous,:saved_at,:kind,:origin,:body,:natural_key,:checksum,:overview)""",
                     record)
        conn.execute("INSERT INTO jobs VALUES(?,?,?)", (command.job, intent, event_id))
    return {"stream": stream, "id": event_id, "duplicate": False}


def audit(path):
    """Проверка всех цепочек, копий входных данных и индекса заданий без обращения к М1."""
    with database(path) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or conn.execute("PRAGMA foreign_key_check").fetchone():
            raise Damaged("Файл журнала повреждён")
        heads = []
        for stream, in conn.execute("SELECT DISTINCT stream FROM events ORDER BY stream"):
            rows = _read(conn, stream)
            if rows[0]["kind"] == "issue":
                data = rows[0]["body"]["data"]
                inputs = {k: data[k] for k in ("series", "returns") if k in data}
                if (digest(inputs) != data["fingerprint"]
                        or any(digest(v["rows"]) != v["sha256"] for v in data["series"].values())):
                    raise Damaged("Нарушена целостность снимка М1")
            head = conn.execute("SELECT checksum,overview FROM events WHERE id=?", (rows[-1]["id"],)).fetchone()
            if json.loads(head["overview"]) != summary(rows):
                raise Damaged("Нарушена целостность сводки")
            heads.append(head["checksum"])
        if conn.execute("SELECT id FROM events EXCEPT SELECT event FROM jobs").fetchone():
            raise Damaged("Не найдено исходное задание")
        jobs = [list(r) for r in conn.execute("SELECT job,intent,event FROM jobs ORDER BY job")]
        return {"streams": len(heads), "events": conn.execute("SELECT count(*) FROM events").fetchone()[0],
                "jobs": len(jobs), "digest": digest([heads, jobs])}
