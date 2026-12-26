"""Отдельные и неизменяемые записи, привязанные к выбранному снимку."""
import hashlib
import sqlite3

import pytest
from fastapi.testclient import TestClient

from scenario_journal.store import append_entry, list_entries


def saved(path, **overrides):
    data = {"kind": "reconstruction", "symbol": "X5", "as_of": "2026-12-18",
            "daily_sha256": "a" * 64, "code_sha256": "b" * 64,
            "payload": {"panel": {"asOf": "2026-12-18", "horizon": None, "scenarios": []}}}
    data.update(overrides)
    return append_entry(path, **data)


def test_journal_is_created_only_on_save_and_records_cannot_be_rewritten(tmp_path):
    path = tmp_path / "journal.sqlite"
    assert list_entries(path, "X5") == [] and not path.exists()
    first = saved(path)
    second = saved(path, kind="note", payload={"text": "Моё наблюдение"})
    entries = list_entries(path, "X5")
    assert {item["id"] for item in entries} == {first["id"], second["id"]}
    assert list_entries(path, "SBER") == []
    with sqlite3.connect(path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE entries SET as_of='2025-01-01' WHERE id=?", (first["id"],))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM entries WHERE id=?", (first["id"],))
    assert len(list_entries(path, "X5")) == 2


def test_unknown_existing_file_is_not_overwritten(tmp_path):
    path = tmp_path / "journal.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE other_program_data (value TEXT)")
        conn.execute("INSERT INTO other_program_data VALUES ('keep')")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="не является журналом"):
        saved(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_journal_rejects_missing_immutability_triggers(tmp_path):
    path = tmp_path / "journal.sqlite"
    saved(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER entries_no_delete")
    with pytest.raises(ValueError, match="перезаписи"):
        saved(path)


def test_api_requires_same_snapshot_and_distinguishes_save_types(tmp_path, monkeypatch):
    from web.app import app
    from web.routers import replay_journal
    from scenario_journal.fingerprint import panel_fingerprint

    monkeypatch.setattr(replay_journal, "JOURNAL_PATH", tmp_path / "journal.sqlite")
    monkeypatch.delenv("INVESTOR_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(replay_journal, "STARTUP_FINGERPRINT", "b" * 64)
    monkeypatch.setattr(replay_journal, "runtime_fingerprint", lambda: "b" * 64)

    async def current(symbol, as_of=None, bars=220):
        return {"scenario_panel": {"symbol": symbol, "asOf": as_of, "daily_data_sha256": "a" * 64,
                                   "horizon": None, "scenarios": [{"estimate": None}]},
                "last": "2026-12-18", "quality_notes": ["Ограничение данных"]}

    monkeypatch.setattr(replay_journal, "live_scenario_history", current)
    client = TestClient(app)
    panel17 = {"symbol": "SBER", "asOf": "2026-12-17", "daily_data_sha256": "a" * 64,
               "horizon": None, "scenarios": [{"estimate": None}]}
    body = {"kind": "reconstruction", "symbol": "SBER", "as_of": "2026-12-17",
            "daily_sha256": "a" * 64, "code_sha256": "b" * 64,
            "panel_sha256": panel_fingerprint(panel17, ["Ограничение данных"])}
    response = client.post("/api/replay-journal", json=body)
    assert response.status_code == 200
    entry = response.json()
    assert entry["kind"] == "reconstruction" and entry["as_of"] == "2026-12-17"
    assert entry["payload"]["panel"]["horizon"] is None
    assert entry["payload"]["panel"]["scenarios"][0]["estimate"] is None
    assert entry["payload"]["data_quality_notes"] == ["Ограничение данных"]
    assert client.post("/api/replay-journal", json={**body, "kind": "captured_now"}).status_code == 409
    assert client.post("/api/replay-journal", json={**body, "daily_sha256": "c" * 64}).status_code == 409
    assert client.post("/api/replay-journal", json={**body, "panel_sha256": "c" * 64}).status_code == 409
    assert client.post("/api/replay-journal", json={**body, "panel_sha256": panel_fingerprint(panel17)}).status_code == 409
    assert client.post("/api/replay-journal", json={**body, "kind": "note", "note": "  "}).status_code == 400
    note = client.post("/api/replay-journal", json={**body, "kind": "note", "note": " Проверка "})
    assert note.status_code == 200 and note.json()["payload"]["text"] == "Проверка"
    panel18 = {**panel17, "asOf": "2026-12-18"}
    captured = client.post("/api/replay-journal", json={**body, "kind": "captured_now", "as_of": "2026-12-18",
                                                        "panel_sha256": panel_fingerprint(panel18, ["Ограничение данных"])})
    assert captured.status_code == 200 and captured.json()["kind"] == "captured_now"
    assert len(client.get("/api/replay-journal?symbol=SBER").json()["entries"]) == 3
    monkeypatch.setattr(replay_journal, "runtime_fingerprint", lambda: "c" * 64)
    assert client.post("/api/replay-journal", json=body).status_code == 409
    assert len(client.get("/api/replay-journal?symbol=SBER").json()["entries"]) == 3
