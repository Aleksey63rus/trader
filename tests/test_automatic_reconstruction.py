"""Реконструкции сохраняются отдельно от реальных записей и зависят от префикса."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from fastapi.testclient import TestClient

from analysis.data_fingerprint import data_slice_id
from scenario_journal import reconstruction
from scenario_journal.store import list_entries


def daily_frame():
    dates = pd.date_range("2026-11-01", periods=30, freq="D")
    return pd.DataFrame({"open": 100., "high": 102., "low": 99., "close": 101., "volume": 1.}, index=dates)


def test_reconstruction_is_reused_only_for_same_prefix_code_and_data_quality(tmp_path, monkeypatch):
    monkeypatch.setattr(reconstruction, "STARTUP_FINGERPRINT", "a" * 64)
    monkeypatch.setattr(reconstruction, "runtime_fingerprint", lambda: "a" * 64)
    frame = daily_frame()
    calls = []

    def run(prefix, notes=None):
        def build():
            calls.append(1)
            return {"symbol": "X5", "asOf": str(prefix.index[-1].date()),
                    "daily_data_sha256": data_slice_id(prefix), "horizon": None,
                    "scenarios": [{"estimate": None}], "calculation": len(calls)}
        return reconstruction.get_reconstruction("X5", prefix, notes or [], build)

    prefix = frame.iloc[:20]
    first, info = run(prefix)
    assert info["status"] == "saved"
    later = frame.copy()
    later.iloc[-1, later.columns.get_loc("high")] += 40
    again, info_again = run(later.iloc[:20])
    assert again == first and info_again["status"] == "reused" and len(calls) == 1

    corrected = prefix.copy()
    corrected.iloc[-1, corrected.columns.get_loc("close")] = 100.5
    corrected_panel, corrected_info = run(corrected)
    assert corrected_info["status"] == "saved" and corrected_panel != first and len(calls) == 2
    _, warning_info = run(prefix, ["Данные требуют проверки"])
    assert warning_info["status"] == "saved" and len(calls) == 3
    monkeypatch.setattr(reconstruction, "STARTUP_FINGERPRINT", "b" * 64)
    monkeypatch.setattr(reconstruction, "runtime_fingerprint", lambda: "b" * 64)
    _, version_info = run(prefix)
    assert version_info["status"] == "saved" and len(calls) == 4
    entries = list_entries(reconstruction.journal_path(), "X5")
    assert len(entries) == 4 and all(item["kind"] == "reconstruction" for item in entries)
    assert all(item["payload"]["automatic"] is True for item in entries)


def test_simultaneous_requests_save_one_reconstruction(monkeypatch):
    monkeypatch.setattr(reconstruction, "STARTUP_FINGERPRINT", "a" * 64)
    monkeypatch.setattr(reconstruction, "runtime_fingerprint", lambda: "a" * 64)
    frame = daily_frame()

    def run(prefix):
        return reconstruction.get_reconstruction("X5", prefix, [], lambda: {
            "symbol": "X5", "asOf": str(prefix.index[-1].date()),
            "daily_data_sha256": data_slice_id(prefix), "horizon": None, "scenarios": [],
        })

    # Сначала создаём журнал, затем одновременно обращаемся к другой дате.
    run(frame.iloc[:1])
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _value: run(frame.iloc[:20]), range(6)))
    assert sum(info["status"] == "saved" for _, info in results) == 1
    assert all(info["status"] in {"saved", "reused"} for _, info in results)
    assert len({info["saved_at"] for _, info in results}) == 1
    assert len(list_entries(reconstruction.journal_path(), "X5")) == 2


def test_unrecognized_journal_does_not_block_calculation_or_get_rewritten(monkeypatch):
    monkeypatch.setattr(reconstruction, "STARTUP_FINGERPRINT", "a" * 64)
    monkeypatch.setattr(reconstruction, "runtime_fingerprint", lambda: "a" * 64)
    path = reconstruction.journal_path()
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE other_data (value TEXT)")
        conn.execute("INSERT INTO other_data VALUES ('preserve')")
    before = path.read_bytes()
    panel, info = reconstruction.get_reconstruction("X5", daily_frame(), [], lambda: {"result": "calculated"})
    assert panel == {"result": "calculated"} and info["status"] == "unavailable"
    assert path.read_bytes() == before


def test_history_and_chart_reuse_same_panel_without_recalculating_past(monkeypatch):
    from web.app import app
    from web.routers import charts, scenario_history

    monkeypatch.setattr(reconstruction, "STARTUP_FINGERPRINT", "a" * 64)
    monkeypatch.setattr(reconstruction, "runtime_fingerprint", lambda: "a" * 64)
    frame = daily_frame()
    current = {"frame": frame, "calls": 0}
    monkeypatch.setattr(scenario_history, "load_chart_frame", lambda *_args: current["frame"])
    monkeypatch.setattr(charts, "load_chart_frame", lambda *_args, **_kw: current["frame"])

    def analyze(*_args):
        current["calls"] += 1
        return [], None

    monkeypatch.setattr(scenario_history, "analyze_history", analyze)
    monkeypatch.setattr(charts, "analyze_chart", lambda *_args: ([], None, [], None))
    monkeypatch.setattr(charts, "find_swings", lambda *_args, **_kw: [])
    monkeypatch.setattr(charts, "find_swings_stable", lambda *_args, **_kw: [])
    client = TestClient(app)
    date = str(frame.index[19].date())
    first = client.get("/api/live-scenarios/SBER", params={"as_of": date}).json()
    assert first["reconstruction"]["status"] == "saved" and current["calls"] == 1
    current["frame"] = pd.concat([frame, frame.iloc[[-1]].set_axis([frame.index[-1] + pd.Timedelta(days=1)])])
    second = client.get("/api/live-scenarios/SBER", params={"as_of": date}).json()
    assert second["reconstruction"]["status"] == "reused" and current["calls"] == 1
    assert second["scenario_panel"] == first["scenario_panel"]
    chart = client.get("/chart/SBER/analysis", params={"as_of": date}).json()
    assert chart["reconstruction"]["status"] == "reused"
    assert chart["scenario_panel"] == first["scenario_panel"]
    assert first["scenario_panel"]["snapshot"].startswith("SBER:D:")
    assert first["scenario_panel"]["horizon"] is None
