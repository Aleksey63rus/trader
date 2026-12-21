"""Очередь не путает старый процесс с повторно использованным PID."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

import research.queue_event_research as queue
from research.queue_event_research import process_start_filetime, wait_for_original


@pytest.mark.skipif(os.name != "nt", reason="Windows process handles")
def test_wait_checks_creation_time_of_the_original_process():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.6)"],
                             creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        started = process_start_filetime(child.pid)
        assert isinstance(started, int)
        with pytest.raises(RuntimeError, match="другим процессом"):
            wait_for_original(child.pid, started + 1)
        assert "завершилось" in wait_for_original(child.pid, started)
    finally:
        child.wait(timeout=5)


def test_queue_continues_after_one_research_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []
    def fake_run(args, **_kwargs):
        calls.append((args[2], args[3]))
        return SimpleNamespace(returncode=1 if args[2] == "research.run_event_research" and args[3] == "TWO" else 0)
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "code_fingerprint", lambda: "fixture-version")
    monkeypatch.setattr(queue, "SYMBOLS", ("ONE", "TWO"))
    monkeypatch.setattr(queue, "wait_for_original", lambda *_args: "Исследование завершено.")
    monkeypatch.setattr(queue.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["queue", "--wait-pid", "12", "--expected-start", "13",
                                       "--workers", "2", "--job-id", "a" * 32])
    queue.main()
    assert calls == [("research.run_event_research", "ONE"),
                     ("research.audit_event_outcomes", "ONE"), ("research.run_event_research", "TWO")]
    log = (tmp_path / "research" / "scenario_event_v1" / ("queue-" + "a" * 32 + ".log")).read_text(encoding="utf8")
    assert "TWO: исследование не опубликовано" in log
    assert "Незавершённые пункты: TWO" in log


def test_queue_stops_before_mixing_versions(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []
    versions = iter(["v1", "v1", "v2"])
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "SYMBOLS", ("ONE", "TWO"))
    monkeypatch.setattr(queue, "wait_for_original", lambda *_args: "Исследование завершено.")
    monkeypatch.setattr(queue, "code_fingerprint", lambda: next(versions))
    monkeypatch.setattr(queue.subprocess, "run", lambda args, **_kwargs: (calls.append(args[3]) or SimpleNamespace(returncode=0)))
    monkeypatch.setattr(sys, "argv", ["queue", "--wait-pid", "12", "--expected-start", "13",
                                       "--workers", "2", "--job-id", "b" * 32])
    queue.main()
    assert calls == ["ONE", "ONE"]
    log = (tmp_path / "research" / "scenario_event_v1" / ("queue-" + "b" * 32 + ".log")).read_text(encoding="utf8")
    assert "Код изменился" in log
    assert "TWO: начало" not in log


def test_queue_does_not_start_if_code_changed_during_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "SYMBOLS", ("ONE",))
    monkeypatch.setattr(queue, "wait_for_original", lambda *_args: "Исследование завершено.")
    monkeypatch.setattr(queue, "code_fingerprint", lambda: "b" * 64)
    monkeypatch.setattr(queue.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("Не запускаем другую версию"))
    monkeypatch.setattr(sys, "argv", ["queue", "--wait-pid", "12", "--expected-start", "13", "--workers", "2",
                                       "--job-id", "c" * 32, "--expected-code", "a" * 64])
    queue.main()
    log = (tmp_path / "research" / "scenario_event_v1" / ("queue-" + "c" * 32 + ".log")).read_text(encoding="utf8")
    assert "Код изменился" in log
    assert "ONE: начало" not in log
