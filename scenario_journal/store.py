"""SQLite-журнал с добавлением записей и без интерфейса перезаписи."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

APPLICATION_ID = 0x49564A31
SCHEMA_VERSION = 1
_LOCK = threading.Lock()


def _verify(conn: sqlite3.Connection) -> None:
    application_id = conn.execute("PRAGMA application_id").fetchone()[0]
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if application_id != APPLICATION_ID or version != SCHEMA_VERSION:
        raise ValueError("Файл не является журналом Investor нужной версии.")
    columns = [row[1] for row in conn.execute("PRAGMA table_info(entries)")]
    if columns != ["id", "saved_at", "kind", "symbol", "as_of", "daily_sha256", "code_sha256", "payload"]:
        raise ValueError("Структура локального журнала не совпадает с ожидаемой.")
    triggers = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='entries'")}
    if not {"entries_no_update", "entries_no_delete"}.issubset(triggers):
        raise ValueError("Защита локального журнала от перезаписи отсутствует.")


def _open_for_append(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with path.open("xb"):
            created = True
    except FileExistsError:
        pass
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=30)
    try:
        if created:
            conn.executescript(f"""
                PRAGMA application_id={APPLICATION_ID};
                PRAGMA user_version={SCHEMA_VERSION};
                CREATE TABLE entries (
                    id TEXT PRIMARY KEY, saved_at TEXT NOT NULL, kind TEXT NOT NULL,
                    symbol TEXT NOT NULL, as_of TEXT NOT NULL, daily_sha256 TEXT NOT NULL,
                    code_sha256 TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TRIGGER entries_no_update BEFORE UPDATE ON entries
                  BEGIN SELECT RAISE(ABORT, 'entries are append-only'); END;
                CREATE TRIGGER entries_no_delete BEFORE DELETE ON entries
                  BEGIN SELECT RAISE(ABORT, 'entries are append-only'); END;
            """)
            conn.commit()
        _verify(conn)
        return conn
    except Exception:
        conn.close()
        raise


def append_entry(path: Path, *, kind: str, symbol: str, as_of: str,
                 daily_sha256: str, code_sha256: str, payload: dict) -> dict:
    if kind not in {"reconstruction", "captured_now", "note"}:
        raise ValueError("Неизвестный вид записи.")
    entry = {"id": uuid4().hex, "saved_at": datetime.now(timezone.utc).isoformat(),
             "kind": kind, "symbol": symbol, "as_of": as_of,
             "daily_sha256": daily_sha256, "code_sha256": code_sha256, "payload": payload}
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with _LOCK:
        with closing(_open_for_append(path)) as conn:
            conn.execute("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?)",
                         (entry["id"], entry["saved_at"], kind, symbol, as_of, daily_sha256, code_sha256, encoded))
            conn.commit()
    return entry


def list_entries(path: Path, symbol: str, limit: int = 50) -> list[dict]:
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as conn:
        _verify(conn)
        rows = conn.execute("SELECT id,saved_at,kind,symbol,as_of,daily_sha256,code_sha256,payload "
                            "FROM entries WHERE symbol=? ORDER BY saved_at DESC,id DESC LIMIT ?",
                            (symbol, limit)).fetchall()
    return [{"id": row[0], "saved_at": row[1], "kind": row[2], "symbol": row[3],
             "as_of": row[4], "daily_sha256": row[5], "code_sha256": row[6],
             "payload": json.loads(row[7])} for row in rows]


def _find_automatic(conn: sqlite3.Connection, symbol: str, as_of: str, daily_sha256: str,
                    code_sha256: str, quality_notes: list[str]) -> dict | None:
    from scenario_journal.fingerprint import panel_fingerprint

    rows = conn.execute(
        "SELECT id,saved_at,payload FROM entries WHERE kind='reconstruction' AND symbol=? "
        "AND as_of=? AND daily_sha256=? AND code_sha256=? ORDER BY saved_at DESC,id DESC",
        (symbol, as_of, daily_sha256, code_sha256),
    )
    for entry_id, saved_at, raw in rows:
        try:
            payload = json.loads(raw)
            panel = payload["panel"]
            if (payload.get("automatic") is not True or payload.get("data_quality_notes") != quality_notes
                    or not isinstance(panel, dict) or panel.get("symbol") != symbol
                    or panel.get("asOf") != as_of or panel.get("daily_data_sha256") != daily_sha256
                    or panel_fingerprint(panel, quality_notes) != payload.get("panel_sha256")):
                continue
            return {"id": entry_id, "saved_at": saved_at, "kind": "reconstruction", "symbol": symbol,
                    "as_of": as_of, "daily_sha256": daily_sha256, "code_sha256": code_sha256,
                    "payload": payload}
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    return None


def find_automatic(path: Path, *, symbol: str, as_of: str, daily_sha256: str,
                   code_sha256: str, quality_notes: list[str]) -> dict | None:
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as conn:
        _verify(conn)
        return _find_automatic(conn, symbol, as_of, daily_sha256, code_sha256, quality_notes)


def append_automatic_once(path: Path, *, symbol: str, as_of: str, daily_sha256: str,
                          code_sha256: str, payload: dict) -> tuple[dict, bool]:
    quality_notes = payload["data_quality_notes"]
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with _LOCK:
        with closing(_open_for_append(path)) as conn:
            # Проверка и добавление в одной транзакции, в том числе при нескольких процессах.
            conn.execute("BEGIN IMMEDIATE")
            existing = _find_automatic(conn, symbol, as_of, daily_sha256, code_sha256, quality_notes)
            if existing is not None:
                conn.rollback()
                return existing, False
            entry = {"id": uuid4().hex, "saved_at": datetime.now(timezone.utc).isoformat(),
                     "kind": "reconstruction", "symbol": symbol, "as_of": as_of,
                     "daily_sha256": daily_sha256, "code_sha256": code_sha256, "payload": payload}
            conn.execute("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?)",
                         (entry["id"], entry["saved_at"], entry["kind"], symbol, as_of,
                          daily_sha256, code_sha256, encoded))
            conn.commit()
            return entry, True
