"""Рабочий контур этапа 2: три инструмента, качество данных и версии."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from analysis.chart_history import display_window, load_chart_frame, monthly_from_daily
from analysis.contour import ACTIVE_SYMBOLS, FROZEN_SYMBOLS, STORED_SYMBOLS
from analysis.data_fingerprint import data_slice_id
from analysis.history import last_bar_is_open, load_sqlite_daily, market_db_path
from analysis.impulse_te import _guidelines
from analysis.market_periods import aggregate_hours, calendar_weeks, closed_daily
from analysis.swing_detector import SwingPoint
from analysis.versions import archive_versions, current_versions
from config import (
    LOOKBACK,
    MARKET_DATA_VERSION,
    MAX_HYPOTHESES,
    MAX_SEARCH_SWINGS,
    MAX_SKIP_PIVOTS,
    RULES_VERSION,
    SEARCH_VERSION,
)
import importlib.util

from web.app import app
from web.routers import charts, scan

ROOT = Path(__file__).resolve().parents[1]
_LOADER = importlib.util.spec_from_file_location("load_markets", ROOT / "data" / "load_markets.py")
load_markets = importlib.util.module_from_spec(_LOADER)
assert _LOADER.loader is not None
_LOADER.loader.exec_module(load_markets)
client = TestClient(app)
BASELINE = json.loads((ROOT / "docs" / "ELLIOTT_STAGE2_BASELINE.json").read_text(encoding="utf-8"))


def _points():
    stamps = pd.date_range("2026-01-01", periods=6, freq="D")
    prices = [10.0, 20.0, 12.0, 24.0, 16.0, 22.0]
    kinds = ["LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH"]
    return [
        SwingPoint(idx=i, timestamp=stamps[i], price=prices[i], kind=kinds[i], confirmed_idx=i)
        for i in range(6)
    ]


def test_working_list_has_one_source():
    assert ACTIVE_SYMBOLS == ("SBER", "GAZP", "IMOEX2")
    assert load_markets.TICKERS == ACTIVE_SYMBOLS
    assert scan.TICKERS == ACTIVE_SYMBOLS
    assert set(STORED_SYMBOLS) - set(ACTIVE_SYMBOLS) == set(FROZEN_SYMBOLS)
    home = client.get("/api/instruments").json()["instruments"]
    assert [row["symbol"] for row in home] == list(ACTIVE_SYMBOLS)
    scan_page = client.get("/scan")
    assert "X5" not in scan_page.text
    calendar = client.get("/calendar")
    assert "X5" not in calendar.text


def test_frozen_background_and_api_are_closed_but_archive_read_works():
    frozen = client.get("/chart/X5/analysis", params={"tf": "D"})
    assert frozen.status_code == 404
    assert "снят с рабочего контура" in frozen.json()["detail"]
    assert client.get("/api/scan/X5").status_code == 404
    assert client.get("/api/live-scenarios/X5").status_code == 404
    assert client.post("/api/markets/refresh", json={"ticker": "X5"}).status_code == 400
    archive = client.get("/api/archive/X5")
    assert archive.status_code == 200
    payload = archive.json()
    assert payload["analysis"] is False
    assert payload["mode"] == "archive_read"
    assert payload["bars"] > 0
    assert market_db_path("X5").exists()
    view = client.get("/chart/X5/view")
    assert view.status_code == 404
    assert "снят с рабочего контура" in view.text


def test_frozen_refresh_is_skipped():
    assert "X5" not in load_markets.TICKERS
    assert client.post("/api/markets/refresh", json={"ticker": "X5"}).status_code == 400
    from analysis.derived_periods import rebuild
    from analysis.history import market_db_path

    skipped = rebuild("X5", market_db_path("X5"))
    assert skipped["status"] == "frozen"


def test_hour_aggregation_matches_source_and_keeps_quality_flag():
    index = pd.to_datetime(["2026-12-18 10:00", "2026-12-18 11:00", "2026-12-18 12:00", "2026-12-18 13:00"])
    frame = pd.DataFrame(
        {"open": [10.0, 11.0, 12.0, 9.0], "high": [11.0, 12.0, 13.0, 12.5],
         "low": [9.5, 10.5, 11.5, 10.0], "close": [11.0, 12.0, 12.5, 12.0],
         "volume": [1.0, 2.0, 3.0, 4.0], "value": [1.0, 2.0, 3.0, 4.0]},
        index=index,
    )
    frame.loc[index[3], "open"] = 13.0
    grouped = aggregate_hours(frame, 4, cutoff=pd.Timestamp("2026-12-19"))
    assert len(grouped) == 1
    row = grouped.iloc[0]
    assert row.open == 10.0
    assert row.high == 13.0
    assert row.low == 9.5
    assert row.close == 12.0
    assert row.volume == 10.0
    assert int(row.bad_source_bars) == 1


def test_closed_period_policy_covers_seven_timeframes():
    daily = pd.DataFrame(
        {"open": [1, 2], "high": [2, 3], "low": [1, 2], "close": [2, 3], "volume": [1, 1]},
        index=pd.to_datetime(["2026-12-17", "2026-12-18"]),
    )
    assert last_bar_is_open(daily, "D", now="2026-12-18 12:00:00")
    assert not last_bar_is_open(daily, "D", now="2026-12-19 00:00:00")
    week = pd.DataFrame(
        {"open": [1], "high": [2], "low": [1], "close": [2], "volume": [1]},
        index=pd.to_datetime(["2026-12-20"]),
    )
    assert last_bar_is_open(week, "W", now="2026-12-18 18:00:00")
    assert last_bar_is_open(week, "W", now="2026-12-20 18:00:00")
    assert not last_bar_is_open(week, "W", now="2026-12-21 00:00:00")
    month = pd.DataFrame(
        {"open": [1], "high": [2], "low": [1], "close": [2], "volume": [1]},
        index=pd.to_datetime(["2026-12-31"]),
    )
    assert last_bar_is_open(month, "M", now="2026-12-31 18:00:00")
    assert not last_bar_is_open(month, "M", now="2027-01-01 00:00:00")
    hour = pd.DataFrame(
        {"open": [1], "high": [2], "low": [1], "close": [2], "volume": [1]},
        index=pd.to_datetime(["2026-12-18 10:00"]),
    )
    assert last_bar_is_open(hour, "1H", now="2026-12-18 10:30:00")
    assert not last_bar_is_open(hour, "1H", now="2026-12-18 11:00:00")
    for code, hours in (("2H", 2), ("4H", 4), ("8H", 8)):
        assert last_bar_is_open(hour, code, now="2026-12-18 10:30:00")
        assert not last_bar_is_open(hour, code, now=pd.Timestamp("2026-12-18 10:00") + pd.Timedelta(hours=hours))
    short = hour.copy()
    short["confirmed_at"] = pd.Timestamp("2026-12-18 10:45:00")
    assert last_bar_is_open(short, "1H", now="2026-12-18 10:40:00")
    assert not last_bar_is_open(short, "1H", now="2026-12-18 10:45:00")
    holiday_week = pd.DataFrame(
        {"open": [1], "high": [2], "low": [1], "close": [2], "volume": [1]},
        index=pd.to_datetime(["2026-12-20"]),
    )
    assert last_bar_is_open(holiday_week, "W", now="2026-12-18 18:00:00")


def test_weekend_session_stays_in_calendar_week():
    daily = pd.DataFrame(
        {"open": [1, 2, 3], "high": [2, 3, 4], "low": [1, 2, 3], "close": [2, 3, 4], "volume": [1, 1, 0]},
        index=pd.to_datetime(["2026-12-18", "2026-12-19", "2026-12-20"]),
    )
    weekly = calendar_weeks(daily, cutoff=pd.Timestamp("2026-12-21"))
    assert len(weekly) == 1
    assert weekly.iloc[0].open == 1
    assert weekly.iloc[0].close == 4
    assert weekly.iloc[0].high == 4
    month = monthly_from_daily(daily, cutoff=pd.Timestamp("2027-01-01"))
    assert len(month) == 1
    assert int(month.iloc[0].bad_source_bars) == 0


def test_unknown_schedule_is_not_a_confirmed_gap():
    from datetime import date
    from market_sessions.calendar import compare_day

    observation = compare_day({"status": "unknown"}, 0, True)
    assert observation != "no_bar_on_scheduled_day"


def test_zero_volume_stays_unknown_and_does_not_reduce_score():
    frame = pd.DataFrame(
        {"open": [10, 20, 12, 24, 16, 22], "high": [11, 21, 13, 25, 17, 23],
         "low": [9, 19, 11, 23, 15, 21], "close": [10, 20, 12, 24, 16, 22],
         "volume": [0, 0, 0, 0, 0, 0]},
        index=pd.date_range("2026-01-01", periods=6, freq="D"),
    )
    hits, score, coverage = _guidelines(_points(), "UP", [], frame, atr=1.0)
    volume = next(item for item in hits if item["name"] == "volume")
    assert volume["result"] == "UNKNOWN"
    known = frame.copy()
    known["volume"] = [5, 6, 7, 8, 4, 3]
    hits_known, score_known, _coverage = _guidelines(_points(), "UP", [], known, atr=1.0)
    volume_known = next(item for item in hits_known if item["name"] == "volume")
    assert volume_known["result"] in {"PASS", "FAIL"}
    if score is not None and score_known is not None and volume_known["result"] == "FAIL":
        assert score >= score_known


def test_stale_cache_is_not_reused_after_input_or_version_change():
    from analysis.data_times import calculation_stamp
    from analysis.versions import cache_version_token
    from web.routers.charts import _analysis_key

    frame = load_chart_frame("SBER", "D")
    first = _analysis_key("SBER", "D", frame, higher=None)
    assert cache_version_token() in first
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] = float(changed["close"].iloc[-1]) + 0.01
    assert _analysis_key("SBER", "D", changed, higher=None) != first
    served = calculation_stamp("2026-12-22 12:00:00", from_cache=True, now="2026-12-22 18:00:00")
    assert served["calculated_at"] == "2026-12-22 12:00:00"
    assert served["from_cache"] is True
    assert served["served_at"] != served["calculated_at"]
    daily = client.get("/chart/SBER/analysis", params={"tf": "D", "period": "1y"}).json()
    hourly = client.get("/chart/SBER/analysis", params={"tf": "4H", "period": "1m"}).json()
    assert daily["calculated_at"]
    assert hourly["calculated_at"]
    assert daily["last_closed_candle"] != hourly["last_closed_candle"]
    assert daily["data_slice_id"] != hourly["data_slice_id"]


def test_slice_fingerprint_is_stable_and_changes_with_input():
    frame = load_chart_frame("SBER", "D")
    first = data_slice_id(frame)
    second = data_slice_id(frame.copy())
    assert first == second
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] = float(changed["close"].iloc[-1]) + 0.01
    assert data_slice_id(changed) != first


def test_display_window_does_not_change_analysis_slice():
    frame = load_chart_frame("GAZP", "D")
    shown = display_window(frame, "1m")
    assert data_slice_id(frame) != data_slice_id(shown) or len(shown) == len(frame)
    assert data_slice_id(frame) == data_slice_id(load_chart_frame("GAZP", "D"))
    assert shown.index[-1] == frame.index[-1]


def test_future_candle_does_not_change_past_prefix():
    frame = load_sqlite_daily("SBER")
    past = closed_daily(frame, as_of="2026-12-18", now=pd.Timestamp("2026-12-22"))
    later = frame.copy()
    later.loc[pd.Timestamp("2026-12-22")] = later.iloc[-1]
    past_again = closed_daily(later, as_of="2026-12-18", now=pd.Timestamp("2026-12-22"))
    assert data_slice_id(past) == data_slice_id(past_again)


def test_versions_are_split_and_archive_is_not_rewritten():
    versions = current_versions()
    assert versions["te_rules_version"] == RULES_VERSION
    assert versions["search_version"] == SEARCH_VERSION
    assert versions["market_data_version"] == MARKET_DATA_VERSION
    archived = archive_versions()
    assert archived["rules_version"] == "TE-2026-12"
    assert archived["search_version"] == "UNKNOWN"
    analysis = client.get("/chart/SBER/analysis", params={"tf": "D", "period": "1y"})
    assert analysis.status_code == 200
    payload = analysis.json()
    assert payload["versions"]["te_rules_version"] == RULES_VERSION
    assert payload["data_slice_id"]
    assert payload["last_closed_candle"]
    assert payload["last_saved_candle"]
    assert payload["timezone"] == "Europe/Moscow"
    assert "calculated_at" in payload
    archive = client.get("/api/scenarios/SBER")
    assert archive.status_code == 200
    assert LOOKBACK == 7
    assert MAX_SEARCH_SWINGS == 32
    assert MAX_SKIP_PIVOTS == 5
    assert MAX_HYPOTHESES == 3


def test_imoex2_bad_candles_are_unchanged_and_zero_volume_is_not_value():
    frame = load_sqlite_daily("IMOEX2")
    for row in BASELINE["imoex2_bad_candles"]:
        stamp = pd.Timestamp(row["date"])
        saved = frame.loc[stamp]
        assert float(saved.open) == float(row["open"])
        assert float(saved.high) == float(row["high"])
        assert float(saved.low) == float(row["low"])
        assert float(saved.close) == float(row["close"])
        assert float(saved.volume) == 0.0
        assert float(saved.open) > float(saved.high) or float(saved.open) < float(saved.low)
    candles = client.get("/chart/IMOEX2/candles", params={"tf": "D", "period": "1y"}).json()
    assert candles["layout"]["meta"]["zero_volume"] is True
    notes = " ".join(candles["layout"]["meta"]["screen_notes"])
    assert "оборот" not in notes.lower() or "не подставляется" in notes.lower() or "нулев" in notes.lower()


def test_frozen_files_and_archives_match_baseline():
    from research.stage2_baseline import sha256_tree, sqlite_logical

    assert sha256_tree(ROOT / "research" / "stage_e")["tree_sha256"] == BASELINE["stage_e"]["tree_sha256"]
    assert sha256_tree(ROOT / "research" / "stage_e1")["tree_sha256"] == BASELINE["stage_e1"]["tree_sha256"]
    assert sha256_tree(ROOT / "trader")["tree_sha256"] == BASELINE["trader"]["tree_sha256"]
    for symbol in FROZEN_SYMBOLS:
        market = sqlite_logical(ROOT / "data" / "markets" / f"{symbol}.sqlite")
        derived = sqlite_logical(ROOT / "data" / "derived_periods" / f"{symbol}.sqlite")
        assert market["sha256"] == BASELINE["frozen_markets"][symbol]["sha256"]
        assert derived["sha256"] == BASELINE["frozen_derived"][symbol]["sha256"]
    assert BASELINE["config"]["LOOKBACK"] == LOOKBACK
    scenarios = client.get("/scenarios")
    assert scenarios.status_code == 200


def test_stage2_reference_and_current_wave_sources():
    """Файлы до начала этапа 2 и рабочий поиск этапа 3 имеют разные контрольные суммы."""
    import hashlib

    snapshot = json.loads((ROOT / "docs" / "ELLIOTT_STAGE3_SEARCH_FILES.json").read_text(encoding="utf-8"))
    assert snapshot["search_version"] == SEARCH_VERSION
    initial = BASELINE["te_rule_files"]
    manifest = json.dumps(initial, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(manifest).hexdigest() == snapshot["stage2_te_rule_files_sha256"]
    changed = snapshot["changed_files_sha256_crlf"]
    added = snapshot["additional_files_sha256_crlf"]
    assert changed.keys() <= initial.keys() and added.keys().isdisjoint(initial)
    # Снимок этапа 2 снят на Windows. Нормализуем только окончания строк Python.
    for name, expected in (initial | changed | added).items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        assert hashlib.sha256(content).hexdigest() == expected, name
