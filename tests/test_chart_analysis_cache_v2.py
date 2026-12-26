"""Проверка того, что повторный разбор соответствует всем использованным данным."""
import json

import pandas as pd
from fastapi.testclient import TestClient

from analysis import analysis_cache_v2, jobs
from analysis.models import WaveCount
from web.routers import charts


def frame(dates, values):
    return pd.DataFrame(
        {"open": values, "high": [v + 2 for v in values], "low": [v - 2 for v in values],
         "close": values, "volume": [100.] * len(values)},
        index=pd.to_datetime(dates),
    )


def count(value, timeframe="1H"):
    return WaveCount(symbol="CACHE", timeframe=timeframe, degree="minor", pattern="impulse",
                     status="developing", direction="UP", score=float(value),
                     points=[{"idx": 0, "price": float(value), "timestamp": "2026-12-01"}])


def test_changed_higher_data_recomputes_and_exact_match_survives_restart(tmp_path, monkeypatch):
    hourly = frame(["2026-12-14 10:00", "2026-12-14 11:00"], [10., 11.])
    first_higher = frame(["2026-12-06", "2026-12-13"], [20., 21.])
    second_higher = first_higher.copy()
    second_higher.loc["2026-12-06", "close"] = 19.
    current = {"higher": first_higher, "calls": 0}

    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    monkeypatch.setattr(jobs, "_JOBS", {})
    monkeypatch.setattr(jobs, "_RUNNING", {})
    monkeypatch.setattr(charts, "_ANALYSIS_CODE_FINGERPRINT", "test-v2")
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: current["higher"])
    monkeypatch.setattr(charts, "clear_htf_cache", lambda: None)
    original_load = charts.load_cached_analysis
    disk_reads = []

    def load_from_disk(key):
        disk_reads.append(key)
        return original_load(key)

    monkeypatch.setattr(charts, "load_cached_analysis", load_from_disk)

    def prepare(_history, **kwargs):
        current["calls"] += 1
        marker = kwargs["htf_df"]["close"].iloc[0]
        return {"found": [count(marker)], "htf_count": count(marker, "W")}

    monkeypatch.setattr(charts, "prepare_search", prepare)
    monkeypatch.setattr(charts, "publish_from_search", lambda prepared: prepared["found"])

    counts1, higher1, found1, higher_count1 = charts.analyze_chart("CACHE", hourly, "1H")
    charts.analyze_chart("CACHE", hourly, "1H")
    assert current["calls"] == 1 and len(disk_reads) == 1
    current["higher"] = second_higher
    counts2, higher2, found2, higher_count2 = charts.analyze_chart("CACHE", hourly, "1H")
    assert current["calls"] == 2
    assert len(disk_reads) == 2
    assert counts1[0].score == found1[0].score == higher_count1.score == higher1["close"].iloc[0] == 20.
    assert counts2[0].score == found2[0].score == higher_count2.score == higher2["close"].iloc[0] == 19.
    assert len(list(tmp_path.glob("*.json"))) == 2

    # После очистки памяти остаётся только дисковый кэш с тем же старшим срезом.
    jobs._JOBS.clear()
    counts3, higher3, found3, higher_count3 = charts.analyze_chart("CACHE", hourly, "1H")
    assert current["calls"] == 2
    assert len(disk_reads) == 3
    assert [item.to_dict() for item in counts3] == [item.to_dict() for item in counts2]
    assert [item.to_dict() for item in found3] == [item.to_dict() for item in found2]
    assert higher_count3.to_dict() == higher_count2.to_dict()
    pd.testing.assert_frame_equal(higher3, higher2)

    monkeypatch.setattr(charts, "_ANALYSIS_CODE_FINGERPRINT", "another-code-version")
    charts.analyze_chart("CACHE", hourly, "1H")
    assert current["calls"] == 3


def test_confirmation_time_affects_key_when_weekly_context_changes(monkeypatch):
    daily = frame(pd.date_range("2026-11-30", "2026-12-13"), [10.] * 14)
    hourly = frame(["2026-12-13 23:00"], [10.])
    hourly["confirmed_at"] = pd.to_datetime(["2026-12-13 23:59"])
    later = hourly.copy()
    later["confirmed_at"] = pd.to_datetime(["2026-12-14 00:00"])
    monkeypatch.setattr(charts, "load_chart_frame", lambda *_args: daily)
    before = charts._higher_timeframe("CACHE", "1H", hourly)
    after = charts._higher_timeframe("CACHE", "1H", later)
    assert len(before) == 1 and len(after) == 2
    assert charts._analysis_key("CACHE", "1H", hourly) != charts._analysis_key("CACHE", "1H", later)


def test_cache_rejects_truncated_modified_or_wrong_key_files(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    result = {"counts": [count(1.)], "found": [], "higher_count": None, "extra": {"note": "ok"}}
    analysis_cache_v2.save_cached_analysis("key", result)
    path = analysis_cache_v2._path_for("key")
    original = path.read_text(encoding="utf-8")
    assert analysis_cache_v2.load_cached_analysis("key")["counts"][0].to_dict() == result["counts"][0].to_dict()
    path.write_text(original[:25], encoding="utf-8")
    assert analysis_cache_v2.load_cached_analysis("key") is None
    altered = json.loads(original)
    altered["payload"]["counts"][0]["score"] = 100.
    path.write_text(json.dumps(altered), encoding="utf-8")
    assert analysis_cache_v2.load_cached_analysis("key") is None
    altered["key_sha256"] = "0" * 64
    path.write_text(json.dumps(altered), encoding="utf-8")
    assert analysis_cache_v2.load_cached_analysis("key") is None


def test_nonfinite_result_does_not_break_analysis_or_create_a_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    analysis_cache_v2.save_cached_analysis("bad", {"counts": [count(float("nan"))]})
    assert analysis_cache_v2.load_cached_analysis("bad") is None
    assert not list(tmp_path.iterdir())


def test_extra_note_is_recomputed_after_intraday_correction(monkeypatch):
    from web.app import app

    daily = frame(["2026-12-13", "2026-12-14"], [10., 11.])
    hourly = frame(["2026-12-14 10:00", "2026-12-14 14:00"], [20., 21.])
    hourly["shortened"] = False
    current = {"hourly": hourly, "calls": 0}
    monkeypatch.setattr(charts, "_EXTRA_CACHE", {})
    monkeypatch.setattr(charts, "_load", lambda *_args: (daily, "D"))
    monkeypatch.setattr(charts, "_four_hour_context", lambda *_args: current["hourly"])
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: None)
    monkeypatch.setattr(charts, "analyze_found", lambda *_args: ([], None, []))

    def review(_symbol, _daily, _timeframe, _counts, *, hourly):
        current["calls"] += 1
        return {"nest_4h": f"{hourly['close'].iloc[-1]} / {int(hourly['shortened'].sum())}"}

    monkeypatch.setattr(charts, "_review_extra", review)
    client = TestClient(app)
    first = client.get("/chart/SBER/review-extra").json()
    assert client.get("/chart/SBER/review-extra").json() == first and current["calls"] == 1
    current["hourly"] = hourly.copy()
    current["hourly"].iloc[-1, current["hourly"].columns.get_loc("close")] = 22.
    second = client.get("/chart/SBER/review-extra").json()
    assert first["nest_4h"] == "21.0 / 0" and second["nest_4h"] == "22.0 / 0"
    assert current["calls"] == 2
    current["hourly"].iloc[-1, current["hourly"].columns.get_loc("shortened")] = True
    third = client.get("/chart/SBER/review-extra").json()
    assert third["nest_4h"] == "22.0 / 1" and current["calls"] == 3


def test_figure_identity_changes_with_weekly_context_when_hourly_data_is_unchanged(monkeypatch):
    from analysis.data_fingerprint import data_slice_id
    from web.app import app

    hourly = frame(["2026-12-14 10:00", "2026-12-14 11:00"], [10., 11.])
    hourly["source"] = "ISS"
    weekly = frame(["2026-12-06", "2026-12-13"], [20., 21.])
    current = {"weekly": weekly}
    monkeypatch.setattr(charts, "_load", lambda *_args: (hourly, "1H"))
    monkeypatch.setattr(charts, "analyze_chart", lambda *_args: ([], current["weekly"], [], None))
    monkeypatch.setattr(charts, "_higher_markup", lambda *_args: (None, []))
    monkeypatch.setattr(charts, "find_swings", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(charts, "_chart_figure", lambda *_args, **_kwargs: {
        "layout": {"meta": {"data_slice_id": data_slice_id(hourly), "screen_notes": []}}, "data": [],
    })
    client = TestClient(app)
    analysis = client.get("/chart/SBER/analysis", params={"tf": "1H"}).json()
    first = client.get("/chart/SBER/figure", params={"tf": "1H"}).json()
    assert first["layout"]["meta"]["analysis_id"] == analysis["analysis_id"]
    current["weekly"] = weekly.copy()
    current["weekly"].iloc[0, current["weekly"].columns.get_loc("close")] = 19.
    second = client.get("/chart/SBER/figure", params={"tf": "1H"}).json()
    assert second["layout"]["meta"]["data_slice_id"] == analysis["data_slice_id"]
    assert second["layout"]["meta"]["analysis_id"] != analysis["analysis_id"]
    current["weekly"] = weekly
    hourly.loc[hourly.index[-1], "source"] = "Finam"
    third = client.get("/chart/SBER/figure", params={"tf": "1H"}).json()
    assert third["layout"]["meta"]["data_slice_id"] == analysis["data_slice_id"]
    assert third["layout"]["meta"]["analysis_id"] != analysis["analysis_id"]


def test_scan_updates_nested_note_after_hourly_data_changes(monkeypatch):
    from web.app import app
    from web.routers import scan

    daily = frame(["2026-12-13", "2026-12-14"], [10., 11.])
    hourly = frame(["2026-12-14 10:00", "2026-12-14 14:00"], [20., 21.])
    hourly["shortened"] = False
    current = {"hourly": hourly, "calls": 0}
    monkeypatch.setattr(scan, "_SCAN_CACHE", {})
    monkeypatch.setattr(scan, "load_chart_frame", lambda *_args: daily)
    monkeypatch.setattr(scan, "_four_hour_context", lambda *_args: current["hourly"])
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: None)
    monkeypatch.setattr(scan, "analyze_history", lambda *_args: ([count(1., "D")], None))

    def nested(_symbol, _daily, _primary, *, hourly):
        current["calls"] += 1
        return f"{hourly['close'].iloc[-1]} / {int(hourly['shortened'].sum())}"

    monkeypatch.setattr(scan, "_nest_4h", nested)
    client = TestClient(app)
    first = client.get("/api/scan/SBER?nest=1").json()
    assert client.get("/api/scan/SBER?nest=1").json() == first and current["calls"] == 1
    current["hourly"] = hourly.copy()
    current["hourly"].iloc[-1, current["hourly"].columns.get_loc("close")] = 22.
    second = client.get("/api/scan/SBER?nest=1").json()
    assert first["nest_4h"] == "21.0 / 0" and second["nest_4h"] == "22.0 / 0"
    assert current["calls"] == 2
    current["hourly"].iloc[-1, current["hourly"].columns.get_loc("shortened")] = True
    third = client.get("/api/scan/SBER?nest=1").json()
    assert third["nest_4h"] == "22.0 / 1" and current["calls"] == 3


def test_previous_wave_note_changes_if_found_candidate_changes(monkeypatch):
    daily = frame(["2026-12-13", "2026-12-14"], [10., 11.])
    current = [count(1., "D")]
    found = [count(2., "D")]
    calls = []
    monkeypatch.setattr(charts, "_CHAIN_CACHE", {})
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: None)

    def chains(_counts, candidates, **_kwargs):
        calls.append(1)
        return [[candidates[0].score]]

    monkeypatch.setattr(charts, "prior_chains", chains)
    assert charts._cached_chains("X5", daily, "D", "1y", current, found) == [[2.]]
    assert charts._cached_chains("X5", daily, "D", "1y", current, found) == [[2.]]
    assert len(calls) == 1
    found[0].score = 3.
    assert charts._cached_chains("X5", daily, "D", "1y", current, found) == [[3.]]
    assert len(calls) == 2


def test_frame_digest_is_reused_only_within_one_chart_request(monkeypatch):
    from web.app import app

    hourly = frame(["2026-12-14 10:00", "2026-12-14 11:00"], [10., 11.])
    original = charts.data_slice_id
    calls = []

    def digest(frame_value):
        calls.append(1)
        return original(frame_value)

    monkeypatch.setattr(charts, "data_slice_id", digest)
    monkeypatch.setattr(charts, "_load", lambda *_args: (hourly, "1H"))
    monkeypatch.setattr(charts, "analyze_chart", lambda *_args: ([], None, [], None))
    monkeypatch.setattr(charts, "_higher_markup", lambda *_args: (None, []))
    monkeypatch.setattr(charts, "find_swings", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(charts, "_chart_figure", lambda *_args, **_kwargs: {
        "layout": {"meta": {"data_slice_id": charts._slice_id(hourly), "screen_notes": []}}, "data": [],
    })
    client = TestClient(app)
    first = client.get("/chart/SBER/analysis", params={"tf": "1H"}).json()
    assert len(calls) == 1
    hourly.iloc[-1, hourly.columns.get_loc("close")] = 10.5
    second = client.get("/chart/SBER/analysis", params={"tf": "1H"}).json()
    assert len(calls) == 2
    assert first["data_slice_id"] != second["data_slice_id"]
