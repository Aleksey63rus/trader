"""М2. Временные базы, без счёта, котировок из сети и запуска стратегий."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import sqlite3
import subprocess
import sys

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from market_data.snapshots import digest, checksum
from scenario_journal import copies, ledger
from scenario_journal.contracts import Command
from scenario_journal.store import append_entry, list_entries
from scenario_journal.workflow import Conflict
from tests.test_m1 import build_fixture, snapshot, change_fixture
from web.app import app
from web.routers.journal import path_for
from web.routers.replay_journal import journal_path


DATA = dict(symbol="SBER", mode="current", bars=2)
SIGNAL = dict(model="Проба", version="1", direction="observe", horizon="1 день",
              parameters={"дней": 2}, features={"закрытие": 100}, source="временная база",
              quality="учебная", entry="вход", exit="выход", cancel="отмена", valid_until="2026-12-30T00:00")
LIMITS = dict(current_lots=1, desired_lots=3, final_lots=2, rubles="200.50", fraction="0.3",
              constraints="только пример", conflict="решение записано вручную")
ISSUE = dict(kind="issue", data=DATA, signals=[SIGNAL], portfolio=LIMITS)
REVISION = dict(kind="revision", signals=[dict(SIGNAL, version="2", cancel="новое условие")], reason="новая версия")
ACCEPT = dict(kind="decision", action="accept", comment="Решение")
FILL = dict(kind="execution", reference="fill-1", occurred="2026-12-27T11:00", side="buy",
            shares=10, price="10.50", expenses="0.5", comment="проверка")
RESULT = dict(kind="outcome", rules="v1", status="open", prices=[], expenses=None, result=None, reason="в процессе")
EXP = dict(kind="experiment", code="v1", idea="Идея", universe_on="2026-01-01", symbols=["SBER"],
           parameters={"окно": 2}, cost_model="задано вручную", metrics=["верно"],
           periods=[dict(name="до", start="2026-01-01", end="2026-02-01")])
ATTEMPT = dict(kind="attempt", status="failed", code="v1", metrics={}, parameters={"дней": 20}, note="ошибка")
ADMIT = dict(kind="admission", verdict="admitted", reason="пример")


def clock():
    return datetime(2026, 12, 27, 11, 0)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    fixtures = build_fixture(tmp_path)
    snap = snapshot(tmp_path, fixtures)
    monkeypatch.setenv("INVESTOR_M1_HOME", str(tmp_path))
    return path_for("work"), tmp_path, fixtures, snap


def add(repo, payload, previous=None, job="firstjob", timer=clock):
    path, home, *_ = repo
    return ledger.submit(path, Command(job=job, previous=previous, body=payload), home=home, clock=timer)


def test_fingerprint_uses_real_input_window_and_links_all_signals(repo):
    path, home, raw, folder = repo
    issued = add(repo, dict(ISSUE, signals=[SIGNAL, dict(SIGNAL, model="Б")], data=dict(DATA, index=True)))
    row, = ledger.history(path, issued["stream"])["events"]
    body = row["body"]
    original = body["data"]
    assert row["origin"] == "current" and original["snapshot"] == folder.name
    assert original["closed_at"] == "2026-12-27T00:00:00"
    assert original["available_at"] == "2026-12-27T10:00:00" and original["as_of"] == "2026-12-27T11:00:00"
    assert original["board"] == "TQBR" and original["calendar"] and original["events_version"]
    assert original["series"]["IMOEX2"]["board"] == "SNDX"
    prices = original["series"]["SBER"]
    assert [x["date"] for x in prices["rows"]] == ["2026-12-25", "2026-12-26"]
    assert prices["sha256"] == digest(prices["rows"])
    assert body["portfolio"]["signals"] == [s["id"] for s in body["signals"]]
    assert all(s["snapshot"] == original["fingerprint"] for s in body["signals"])
    change_fixture(raw[0], "UPDATE candles SET close=101 WHERE ts LIKE '2026-12-27%'")
    snapshot(home, raw, 2)
    same = add(repo, dict(ISSUE, data=dict(DATA, index=True)), job="new-open")
    assert ledger.history(path, same["id"])["events"][0]["body"]["data"]["fingerprint"] == original["fingerprint"]
    change_fixture(raw[0], "UPDATE candles SET close=101 WHERE ts LIKE '2026-12-26%'")
    snapshot(home, raw, 3)
    changed = add(repo, dict(ISSUE, data=dict(DATA, index=True)), job="new-data")
    assert ledger.history(path, changed["id"])["events"][0]["body"]["data"]["fingerprint"] != original["fingerprint"]
    assert ledger.history(path, issued["id"])["events"][0] == row


def test_reconstruction_is_explicit_and_cannot_create_execution(repo):
    path = repo[0]
    past = dict(ISSUE, data=dict(DATA, mode="reconstruction", at="2026-12-26T14:00"))
    root = add(repo, past)
    entry = ledger.history(path, root["id"])["events"][0]
    data = entry["body"]["data"]
    assert entry["origin"] == "reconstruction" and data["assumed"] and data["available_at"] is None
    assert data["last"] == "2026-12-25" and data["checks"]["status"] == "observe"
    with pytest.raises(Conflict):
        add(repo, FILL, root["id"], "wrongjob")
    after = add(repo, dict(ISSUE, data=dict(DATA, mode="reconstruction", at="2026-12-27T10:24")), job="archived")
    assert ledger.history(path, after["id"])["summary"]["origin"] == "reconstruction"
    with pytest.raises(ValueError):
        add(repo, dict(ISSUE, data=dict(DATA, mode="reconstruction", at="2027-01-01T12:00")), job="future-1")


def test_concurrency_idempotency_and_version_guard(repo):
    path = repo[0]
    with ThreadPoolExecutor(max_workers=6) as pool:
        receipts = list(pool.map(lambda i: add(repo, ISSUE, job=f"task-job-{i%2}"), range(10)))
    assert len({r["id"] for r in receipts}) == 1 and sum(not r["duplicate"] for r in receipts) == 1
    root = receipts[0]["id"]
    assert ledger.audit(path)["events"] == 1
    with pytest.raises(Conflict):
        add(repo, EXP, job="task-job-1")
    def decide(i):
        try:
            return add(repo, dict(ACCEPT, comment=str(i)), root, f"decision-{i}")
        except Conflict:
            return None
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(bool(r) for r in pool.map(decide, range(6))) == 1
    assert ledger.audit(path)["events"] == 2


@pytest.mark.parametrize("action", ["unanswered", "accept", "reject", "defer", "modify"])
def test_change_does_not_rewrite_prior_card_or_mean_execution(repo, action):
    path = repo[0]
    root = add(repo, ISSUE)["id"]
    original = ledger.history(path, root)
    decision = add(repo, dict(ACCEPT, action=action, change="условие" if action=="modify" else None),
                   root, "decision")
    assert ledger.history(path, root)["summary"]["decision"] == action
    assert ledger.history(path, root)["summary"]["executions"] == 0
    updated = add(repo, REVISION, decision["id"], "revision")
    new = ledger.history(path, root)
    assert new["summary"]["revision"] == 2 and new["summary"]["decision"] == "unanswered"
    assert new["events"][-1]["origin"] == "user" and new["events"][-1]["body"]["release"] == root
    assert new["events"][-1]["previous"] == decision["id"]
    assert ledger.history(path, root, through=root) == original
    assert ledger.history(path, root, through=decision["id"])["summary"]["decision"] == action
    assert add(repo, REVISION, decision["id"], "revision")["id"] == updated["id"]

    assert add(repo, dict(ACCEPT, action=action, change="условие" if action=="modify" else None),
               root, "same-new")["duplicate"]
    with pytest.raises(Conflict):
        add(repo, dict(ACCEPT, comment="Другая правка из старой вкладки"), root, "bad-stale")


def test_allocation_execution_correction_and_result(repo):
    path = repo[0]
    root = add(repo, ISSUE)["id"]
    first = add(repo, ACCEPT, root, "decision")["id"]
    portfolio = add(repo, {"kind":"portfolio", **LIMITS}, first, "allocate")["id"]
    assert ledger.history(path, root)["summary"]["decision"] == "unanswered"
    decision = add(repo, ACCEPT, portfolio, "decision2")["id"]
    fill = add(repo, FILL, decision, "fill-job")["id"]
    with pytest.raises(Conflict):
        add(repo, FILL, fill, "repeated")
    amended = add(repo, dict(FILL, corrects=fill, shares=2), fill, "corrected")["id"]
    obs = add(repo, RESULT, amended, "progress")["id"]
    with pytest.raises(ValueError):
        add(repo, dict(RESULT,status="expired"), obs, "too-early")
    done = dict(RESULT, status="completed", expenses="1", result="Проверено", prices=[
        {"at":"2026-12-27T11:01","price":"101"}])
    with pytest.raises(ValueError):
        add(repo, done, obs, "future-price")
    add(repo, done, obs, "finished", lambda: datetime(2026,12,27,11,2))
    history = ledger.history(path, root)
    rows = history["events"]
    assert rows[3]["body"]["portfolio"] == portfolio
    assert rows[4]["body"]["decision"] == rows[5]["body"]["decision"] == decision
    assert history["summary"]["executions"] == 1
    assert rows[4]["body"]["shares"] == 10 and rows[5]["body"]["shares"] == 2
    assert rows[-1]["body"]["supersedes"] == obs and not rows[-1]["body"]["unfinished"]
    assert rows[-2]["body"]["unfinished"] and rows[-2]["body"]["expenses"] is None


def test_experiment_links_attempts_and_decision_version(repo):
    path = repo[0]
    exp = add(repo, EXP)["id"]
    fail = add(repo, ATTEMPT, exp, "try-no-1")["id"]
    with pytest.raises(Conflict):
        add(repo, ADMIT, fail, "no-admit")
    with pytest.raises(ValueError):
        add(repo, dict(ATTEMPT, status="finished"), fail, "no-metrics")
    good = add(repo, dict(ATTEMPT,status="finished",metrics={"верно":1}), fail, "try-no-2")["id"]
    accepted = add(repo, ADMIT, good, "approval")
    idea = add(repo, dict(ISSUE, experiment=exp), job="exp-idea")
    assert ledger.history(path, idea["id"])["events"][0]["body"]["experiment_version"] == accepted["id"]
    add(repo, ATTEMPT, accepted["id"], "try-no-3")
    result = ledger.history(path, exp)
    assert result["events"][3]["body"]["attempts"] == [fail, good]
    assert result["summary"]["attempts"] == 3 and result["summary"]["admission"] == "pending"
    with pytest.raises(Conflict):
        add(repo, dict(ISSUE, data=dict(DATA, symbol="GAZP"), experiment=exp), job="exp-gazp")
    with pytest.raises(Conflict):
        add(repo, ATTEMPT, idea["id"], "bad-link")


@pytest.mark.parametrize("body", [
    dict(ISSUE, signals=[SIGNAL,SIGNAL]), dict(ISSUE, data=dict(DATA, at="2026-12-27T09:00")),
    dict(ISSUE, data=dict(DATA, symbol="IMOEX2")), dict(ISSUE, data=dict(DATA, bars=0)),
    dict(ISSUE, portfolio=dict(LIMITS, fraction="1.23")), dict(ISSUE, signals=[dict(SIGNAL, version="")]),
    dict(ISSUE, data=dict(DATA, fingerprint="fake")), dict(ISSUE, saved_at="2026-01-01"),
    dict(ISSUE, signals=[dict(SIGNAL, valid_until="2026-02-31T00:00")]),
    dict(ISSUE, portfolio=dict(LIMITS,rubles="NaN")), dict(EXP, symbols=["SBER", "SBER"]),
    dict(ACCEPT,action="modify"), dict(RESULT,status="completed")
])
def test_invalid_body_rejected(body):
    with pytest.raises(ValidationError):
        Command(job="rejected", body=body, previous="f"*32 if body["kind"] in {"decision","outcome"} else None)


def test_journal_survives_cache_loss_and_restart(repo):
    path, home, _, folder = repo
    root = add(repo, ISSUE)["id"]
    decision = add(repo, ACCEPT, root, "decision")
    add(repo, REVISION, decision["id"], "revision")
    initial = ledger.history(path, root)
    cache = home / "cache"
    cache.mkdir()
    own_file = cache / "journal-test.tmp"
    own_file.write_text("cache")
    own_file.unlink()
    cache.rmdir()
    (folder / "events.json").unlink()
    code = ("import sys,json; from scenario_journal.ledger import history,Path; "
            "print(json.dumps(history(Path(sys.argv[1]),sys.argv[2])))")
    answer = subprocess.check_output([sys.executable, "-B", "-c", code, str(path), root])
    assert json.loads(answer) == initial
    assert add(repo, ISSUE)["duplicate"]


def test_backup_restore_all_versions_and_job_keys(repo,tmp_path):
    path = repo[0]
    root = add(repo, ISSUE)["id"]
    edit = add(repo, ACCEPT, root, "decision")
    before = ledger.history(path, root)
    info = copies.backup(path)
    assert copies.copies(path) == [info["file"]]
    add(repo, REVISION, edit["id"], "revision")
    target = tmp_path / "restored.sqlite"
    restored = copies.restore(path, info["file"], target)
    assert restored["digest"] == info["digest"]
    assert ledger.history(target, root) == before and ledger.audit(path)["events"] == 3
    assert add((target,*repo[1:]), ACCEPT, root, "decision")["duplicate"]
    with pytest.raises(FileExistsError):
        copies.restore(path, info["file"], path)
    with pytest.raises(ValueError):
        copies.restore(path, "../other.sqlite", target)
    with (copies.folder(path)/info["file"]).open("ab") as out:
        out.write(b"broken")
    with pytest.raises(ledger.Damaged):
        copies.restore(path, info["file"])
    assert ledger.audit(path)["events"] == 3


def test_no_update_delete_and_untrusted_schema(repo):
    path = repo[0]
    root = add(repo, ISSUE)["id"]
    with sqlite3.connect(path) as con:
        for query in ("UPDATE events SET origin='manual'", "DELETE FROM events", "DELETE FROM jobs"):
            with pytest.raises(sqlite3.IntegrityError):
                con.execute(query)
        con.execute("DROP TRIGGER events_no_update")
        con.execute("UPDATE events SET origin='manual'")
        con.execute(ledger.DDL["events_no_update"])
    with pytest.raises(ledger.Damaged):
        ledger.history(path, root)
    with pytest.raises(ledger.Damaged):
        ledger.audit(path)
    with sqlite3.connect(path) as con:
        con.execute("PRAGMA user_version=1000")
    with pytest.raises(ledger.Damaged):
        ledger.catalog(path)


def test_api_old_archive_is_read_only_and_books_separate(repo,monkeypatch):
    monkeypatch.setattr(ledger, "now", clock)
    old = journal_path()
    append_entry(old, kind="note", symbol="SBER", as_of="2026-12-25",
                 daily_sha256="a"*64, code_sha256="b"*64, payload={"note":"<не менять>"})
    sha = checksum(old)
    client = TestClient(app, headers={"x-investor-journal":"m2"})
    url = "/api/m2/work"
    assert client.get("/journal").status_code == 200
    assert client.get(url+"/streams").json()["items"] == [] and not repo[0].exists()
    assert client.get("/api/m2/archive/SBER").json()["entries"] == list_entries(old,"SBER")
    cmd = {"job":"test-api","body":EXP}
    assert client.post(url+"/events",json=cmd,headers={"origin":"https://invalid.test"}).status_code == 403
    assert TestClient(app).post(url+"/events",json=cmd).status_code == 403
    x = client.post(url+"/events", json=cmd).json()
    assert client.post(url+"/events", json=cmd).json()["duplicate"]
    assert client.post(url+"/events", json={**cmd,"body":ISSUE}).status_code == 409
    assert client.get("/api/m2/example/streams").json()["items"] == []
    assert client.get("/api/m2/example/streams/"+x["id"]).status_code == 404
    assert client.get(url+"/streams/"+x["id"]).json()["events"][0]["body"]["idea"] == "Идея"
    b = client.post(url+"/backups").json()
    assert client.post(url+"/restore/"+b["file"]).json()["digest"] == b["digest"]
    assert checksum(old) == sha
