from pathlib import Path

from analysis.jobs import run_once, status
from analysis.ohlcv_snapshot import snapshot_record
import pandas as pd


def test_failed_job_can_be_retried():
    calls = {"n": 0}

    def worker():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return {"ok": True}

    first = run_once("retry-key", worker)
    second = run_once("retry-key", worker)
    assert first["status"] == "error"
    assert second["status"] == "done"
    assert calls["n"] == 2


def test_duplicate_job_does_not_run_twice():
    calls = {"n": 0}

    def worker():
        calls["n"] += 1
        return {"ok": True}

    first = run_once("same", worker)
    second = run_once("same", worker)
    assert first["status"] == "done"
    assert second["status"] == "done"
    assert calls["n"] == 1
    assert status("same")["status"] == "done"


def test_snapshot_id_reuses_hash_until_file_changes(tmp_path: Path):
    from analysis.history import snapshot_id

    path = tmp_path / "SBER.sqlite"
    path.write_bytes(b"first-bytes")
    first = snapshot_id(path)
    again = snapshot_id(path)
    archived = snapshot_id(path, rules_version="TE-2026-12")
    assert archived != first and archived.endswith(":TE-2026-12")
    assert snapshot_id(path) == first
    path.write_bytes(b"second-bytes-changed")
    changed = snapshot_id(path)
    assert first == again
    assert first != changed
    assert first.startswith("SBER:")


def test_analysis_cache_roundtrip(tmp_path: Path, monkeypatch):
    from analysis import analysis_cache
    from analysis.models import WaveCount

    monkeypatch.setattr(analysis_cache, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache, "cache_enabled", lambda: True)
    count = WaveCount(
        symbol="SBER",
        timeframe="D",
        degree="intermediate",
        pattern="impulse",
        status="developing",
        direction="UP",
        score=1.0,
    )
    analysis_cache.save_cached_analysis("sber-d", {"counts": [count], "found": [count], "higher_count": count, "extra": {"note": "ok"}})
    loaded = analysis_cache.load_cached_analysis("sber-d")
    assert loaded is not None
    assert loaded["counts"][0].pattern == "impulse"
    assert loaded["found"][0].symbol == "SBER"
    assert loaded["higher_count"].score == 1.0
    assert loaded["extra"]["note"] == "ok"
    assert analysis_cache.load_cached_analysis("missing") is None


def test_snapshot_uses_rows_not_file_hash(tmp_path: Path):
    frame = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [1.0], "close": [1.5], "volume": [0.0]},
        index=pd.to_datetime(["2026-12-18"]),
    )
    path = tmp_path / "IMOEX2.sqlite"
    path.write_bytes(b"sqlite-placeholder")
    record = snapshot_record(path, "IMOEX2", "D", frame)
    assert record["method"] == "ohlcv-sqlite-v1"
    assert "хешу файла" in record["note"]
    assert record["snapshot_id"].startswith("IMOEX2:D:")
