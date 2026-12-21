"""Очередь длительного анализа: один ключ, повтор не запускает второй расчёт."""
from __future__ import annotations

import threading
from typing import Callable

_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}
_RUNNING: dict[str, threading.Event] = {}


def status(key: str) -> dict:
    with _LOCK:
        job = _JOBS.get(key)
        if job is None:
            return {"key": key, "status": "missing"}
        return dict(job)


def remember(key: str, result: dict) -> None:
    with _LOCK:
        current = _JOBS.get(key)
        if current and current.get("status") == "running":
            return
        _JOBS[key] = {"key": key, "status": "done", "result": result}


def run_once(key: str, worker: Callable[[], dict]) -> dict:
    with _LOCK:
        current = _JOBS.get(key)
        if current and current.get("status") == "done":
            return dict(current)
        waiter = _RUNNING.get(key)
        if waiter is None:
            waiter = threading.Event()
            _RUNNING[key] = waiter
            _JOBS[key] = {"key": key, "status": "running"}
            owner = True
        else:
            owner = False
    if not owner:
        waiter.wait(timeout=600)
        return status(key)
    try:
        result = worker()
        payload = {"key": key, "status": "done", "result": result}
    except Exception:
        payload = {"key": key, "status": "error", "detail": "Расчёт не завершился. Повторите запрос."}
    with _LOCK:
        _JOBS[key] = payload
        event = _RUNNING.pop(key, None)
        if event is not None:
            event.set()
    return dict(payload)
