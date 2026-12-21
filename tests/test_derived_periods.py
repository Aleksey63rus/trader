"""Производные свечи, причинность и сохранность исходной базы."""
import hashlib
import importlib.util
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import analysis.chart_history as chart_history
import analysis.derived_periods as derived
import analysis.market_periods as periods


@pytest.fixture
def saved_market(tmp_path, monkeypatch):
    source = tmp_path / "TEST.sqlite"
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE candles (timeframe TEXT NOT NULL, ts TEXT NOT NULL, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL, value REAL, source TEXT NOT NULL, PRIMARY KEY(timeframe, ts))")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        dates = ["2026-11-27 09:00", "2026-11-27 10:00", "2026-11-27 11:00",
                 "2026-11-27 14:00", "2026-11-27 15:00", "2026-11-28 09:00",
                 "2026-11-28 10:00", "2026-11-30 09:00", "2026-11-30 10:00"]
        for index, stamp in enumerate(dates):
            price = 100.0 + index
            conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
                "1H", stamp + ":00", price, price + 2, price - 1, price + 1,
                index + 1, (index + 1) * 100, "Финам" if index == 1 else "ISS",
            ))
        for index, stamp in enumerate(("2026-11-20", "2026-11-27", "2026-11-28", "2026-11-30", "2026-12-01")):
            price = 100.0 + index
            conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
                "D", stamp + " 00:00:00", price, price + 2, price - 1, price + 1,
                index + 1, (index + 1) * 100, "ISS",
            ))
    monkeypatch.setenv("INVESTOR_DERIVED_PERIODS", "1")
    monkeypatch.setattr(derived, "DERIVED_DIR", tmp_path / "derived")
    monkeypatch.setattr(chart_history, "market_db_path", lambda _symbol: source)
    monkeypatch.setattr(periods, "moscow_now", lambda: pd.Timestamp("2026-12-03 12:00"))
    return source


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("cutoff", ["2026-11-27 11:30", "2026-11-27 15:00", "2026-11-28 00:00", "2026-11-29 00:00", "2026-11-30 11:00"])
def test_stored_hours_match_recalculation_at_each_cutoff(saved_market, size, cutoff):
    hourly = chart_history._read_stored("TEST", "1H")
    expected = periods.aggregate_hours(hourly, size, cutoff=pd.Timestamp(cutoff))
    actual = chart_history.load_chart_frame("TEST", f"{size}H", as_of=cutoff.replace(" ", "T"))
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_freq=False)


def test_source_file_stays_byte_identical(saved_market):
    before = hashlib.sha256(saved_market.read_bytes()).hexdigest()
    report = derived.rebuild("TEST", saved_market)
    assert report["status"] == "rebuilt"
    assert hashlib.sha256(saved_market.read_bytes()).hexdigest() == before
    assert derived.cache_path("TEST").exists()


def test_warm_read_does_not_regroup(saved_market, monkeypatch):
    derived.rebuild("TEST", saved_market)
    monkeypatch.setattr(derived, "aggregate_hours", lambda *_args, **_kw: (_ for _ in ()).throw(AssertionError("повторная сборка")))
    result = chart_history.load_chart_frame("TEST", "4H", as_of="2026-11-28")
    assert len(result) > 0
    assert result["source_hours"].sum() == 7


def test_revision_of_old_hour_invalidates_stored_period(saved_market):
    before = chart_history.load_chart_frame("TEST", "2H", as_of="2026-11-28")
    with sqlite3.connect(saved_market) as conn:
        conn.execute("UPDATE candles SET high=999 WHERE timeframe='1H' AND ts='2026-11-27 09:00:00'")
    assert derived.rebuild("TEST", saved_market)["status"] == "rebuilt"
    after = chart_history.load_chart_frame("TEST", "2H", as_of="2026-11-28")
    assert before.iloc[0].high != 999
    assert after.iloc[0].high == 999


def test_new_and_revised_tail_rebuilds_only_affected_days(saved_market, monkeypatch):
    derived.rebuild("TEST", saved_market)
    with sqlite3.connect(saved_market) as conn:
        conn.execute("UPDATE candles SET high=300 WHERE timeframe='1H' AND ts='2026-11-30 09:00:00'")
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "1H", "2026-11-30 11:00:00", 110, 112, 109, 111, 2, 200, "ISS",
        ))
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "D", "2026-12-02 00:00:00", 110, 112, 109, 111, 2, 200, "ISS",
        ))
    original = derived.aggregate_hours
    seen = []
    def check_tail(frame, size, **kwargs):
        seen.append(frame.index.min())
        return original(frame, size, **kwargs)
    monkeypatch.setattr(derived, "aggregate_hours", check_tail)
    report = derived.rebuild("TEST", saved_market)
    assert report["status"] == "tail_updated"
    assert all(stamp >= pd.Timestamp("2026-11-30") for stamp in seen)
    hourly, daily = derived._source_frames(saved_market)
    cutoff = pd.Timestamp("2026-12-03")
    for size in (2, 4, 8):
        stored, _ = derived.try_load("TEST", saved_market, f"{size}H", cutoff)
        expected = periods.aggregate_hours(hourly, size, cutoff=cutoff)
        pd.testing.assert_frame_equal(expected, stored, check_dtype=False, check_freq=False)
    for code, expected in (("W", periods.calendar_weeks(daily, cutoff=cutoff)),
                           ("M", chart_history.monthly_from_daily(daily, cutoff=cutoff))):
        stored, _ = derived.try_load("TEST", saved_market, code, cutoff)
        pd.testing.assert_frame_equal(expected, stored, check_dtype=False, check_freq=False)


def test_removed_last_day_does_not_leave_stale_periods(saved_market):
    derived.rebuild("TEST", saved_market)
    with sqlite3.connect(saved_market) as conn:
        conn.execute("DELETE FROM candles WHERE timeframe='1H' AND ts >= '2026-11-30'")
    assert derived.rebuild("TEST", saved_market)["status"] == "tail_updated"
    hourly, _ = derived._source_frames(saved_market)
    cutoff = pd.Timestamp("2026-12-03")
    for size in (2, 4, 8):
        actual, _ = derived.try_load("TEST", saved_market, f"{size}H", cutoff)
        pd.testing.assert_frame_equal(periods.aggregate_hours(hourly, size, cutoff=cutoff), actual,
                                      check_dtype=False, check_freq=False)


def test_tail_update_across_month_and_year_matches_full_recalculation(saved_market):
    derived.rebuild("TEST", saved_market)
    with sqlite3.connect(saved_market) as conn:
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "1H", "2027-01-02 10:00:00", 110, 112, 109, 111, 2, 200, "ISS",
        ))
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "D", "2027-01-02 00:00:00", 110, 112, 109, 111, 2, 200, "ISS",
        ))
    assert derived.rebuild("TEST", saved_market)["status"] == "tail_updated"
    hourly, daily = derived._source_frames(saved_market)
    cutoff = pd.Timestamp("2027-01-04")
    for size in (2, 4, 8):
        actual, _ = derived.try_load("TEST", saved_market, f"{size}H", cutoff)
        pd.testing.assert_frame_equal(periods.aggregate_hours(hourly, size, cutoff=cutoff), actual,
                                      check_dtype=False, check_freq=False)
    for code, expected in (("W", periods.calendar_weeks(daily, cutoff=cutoff)),
                           ("M", chart_history.monthly_from_daily(daily, cutoff=cutoff))):
        actual, _ = derived.try_load("TEST", saved_market, code, cutoff)
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_freq=False)


def test_interrupted_update_rolls_back_and_never_serves_stale_data(saved_market, monkeypatch):
    derived.rebuild("TEST", saved_market)
    target = derived.cache_path("TEST")
    with sqlite3.connect(target) as conn:
        old_rows = conn.execute("SELECT COUNT(*) FROM periods").fetchone()[0]
        old_token = dict(conn.execute("SELECT key,value FROM metadata"))["source_token"]
    with sqlite3.connect(saved_market) as conn:
        conn.execute("UPDATE candles SET high=300 WHERE timeframe='1H' AND ts='2026-11-30 09:00:00'")
    original = derived._records
    def interrupted(code, frame):
        yield from list(original(code, frame))[:1]
        raise RuntimeError("проверочный сбой")
    monkeypatch.setattr(derived, "_records", interrupted)
    with pytest.raises(RuntimeError, match="проверочный сбой"):
        derived.rebuild("TEST", saved_market)
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT COUNT(*) FROM periods").fetchone()[0] == old_rows
        assert dict(conn.execute("SELECT key,value FROM metadata"))["source_token"] == old_token
    assert derived.try_load("TEST", saved_market, "4H", pd.Timestamp("2026-12-03"), build=False) is None


def test_minute_only_update_does_not_rebuild_unchanged_hours(saved_market, monkeypatch):
    derived.rebuild("TEST", saved_market)
    with sqlite3.connect(saved_market) as conn:
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "1M", "2026-11-27 09:00:00", 10, 11, 9, 10, 1, 10, "ISS",
        ))
    monkeypatch.setattr(derived, "aggregate_hours", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("повторная сборка")))
    report = derived.rebuild("TEST", saved_market)
    assert report["status"] == "source_unchanged"
    assert derived.try_load("TEST", saved_market, "4H", pd.Timestamp("2026-11-29")) is not None


def test_source_change_while_reading_cached_data_is_not_returned(saved_market, monkeypatch):
    derived.rebuild("TEST", saved_market)
    token = derived.source_token(saved_market)
    observations = iter((token, token + "changed"))
    monkeypatch.setattr(derived, "source_token", lambda _path: next(observations))
    assert derived.try_load("TEST", saved_market, "4H", pd.Timestamp("2026-11-29"), build=False) is None


def test_wal_write_invalidates_saved_rows_without_waiting_for_checkpoint(saved_market):
    conn = sqlite3.connect(saved_market)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        derived.rebuild("TEST", saved_market)
        old = chart_history.load_chart_frame("TEST", "2H", as_of="2026-11-28")
        conn.execute("UPDATE candles SET high=888 WHERE timeframe='1H' AND ts='2026-11-27 09:00:00'")
        conn.commit()
        assert Path(str(saved_market) + "-wal").exists()
        changed = chart_history.load_chart_frame("TEST", "2H", as_of="2026-11-28")
        assert old.iloc[0].high != 888
        assert changed.iloc[0].high == 888
    finally:
        conn.close()


def test_before_first_hour_keeps_the_original_empty_contract(saved_market):
    hourly = chart_history._read_stored("TEST", "1H")
    cutoff = pd.Timestamp("2026-11-27 08:30")
    expected = periods.aggregate_hours(hourly, 8, cutoff=cutoff)
    actual = chart_history.load_chart_frame("TEST", "8H", as_of="2026-11-27T08:30")
    pd.testing.assert_frame_equal(expected, actual)


def test_hour_crossing_midnight_is_hidden_until_it_really_closes(saved_market):
    with sqlite3.connect(saved_market) as conn:
        conn.execute("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", (
            "1H", "2026-11-30 23:30:00", 110, 112, 109, 111, 2, 200, "ISS",
        ))
    derived.rebuild("TEST", saved_market)
    hourly = chart_history._read_stored("TEST", "1H")
    for stamp in ("2026-12-01 00:15", "2026-12-01 00:30"):
        cutoff = pd.Timestamp(stamp)
        expected = periods.aggregate_hours(hourly, 4, cutoff=cutoff)
        actual, _ = derived.try_load("TEST", saved_market, "4H", cutoff)
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_freq=False)


def test_revised_daily_bar_invalidates_saved_week(saved_market):
    before = chart_history.load_chart_frame("TEST", "W", as_of="2026-11-30")
    with sqlite3.connect(saved_market) as conn:
        conn.execute("UPDATE candles SET high=999 WHERE timeframe='D' AND ts='2026-11-27 00:00:00'")
    after = chart_history.load_chart_frame("TEST", "W", as_of="2026-11-30")
    assert before.iloc[-1].high != 999
    assert after.iloc[-1].high == 999


def test_refresh_rebuilds_saved_periods_without_touching_old_derived_rows(saved_market, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "data" / "load_markets.py"
    spec = importlib.util.spec_from_file_location("period_test_loader", script)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    monkeypatch.setattr(loader, "OUT_DIR", saved_market.parent)
    monkeypatch.setattr(loader, "TICKERS", ("TEST",))
    monkeypatch.setattr(loader, "primary_board", lambda _symbol: {})
    monkeypatch.setattr(loader, "candle_url", lambda *_args: "test")

    def fetched(_url, interval, *_args, **_kwargs):
        return pd.DataFrame({"ts": [pd.Timestamp("2026-11-27 09:00" if interval == 60 else "2026-11-27")],
                             "open": [100.], "high": [999.], "low": [99.], "close": [101.],
                             "volume": [1.], "value": [100.]})

    monkeypatch.setattr(loader, "fetch_interval", fetched)
    derived.rebuild("TEST", saved_market)
    report = loader.refresh_ticker("TEST", till="2026-11-30", start_from="2026-11-27")
    assert report["derived_periods"]["status"] == "rebuilt"
    after = chart_history.load_chart_frame("TEST", "2H", as_of="2026-11-28")
    assert after.iloc[0].high == 999


def test_8h_chart_api_includes_complete_candles(saved_market):
    from fastapi.testclient import TestClient
    from web.app import app

    response = TestClient(app).get("/chart/TEST/candles", params={"tf": "8H", "period": "1m", "as_of": "2026-11-28"})
    assert response.status_code == 200
    assert response.json()["layout"]["meta"]["timeframe"] == "8H"


def test_higher_timeframe_uses_same_closed_prefix(saved_market, monkeypatch):
    from web.routers import charts

    monkeypatch.setattr(charts, "market_db_path", lambda _symbol: saved_market)
    daily = chart_history.load_chart_frame("TEST", "D", as_of="2026-11-30")
    derived.rebuild("TEST", saved_market)
    expected = periods.calendar_weeks(daily)
    monkeypatch.setattr(charts, "calendar_weeks", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("повторная сборка")))
    cached = charts._higher_timeframe("TEST", "D", daily)
    pd.testing.assert_frame_equal(expected, cached, check_dtype=False, check_freq=False)


def test_higher_timeframe_never_mixes_older_daily_and_newer_stored_week(saved_market, monkeypatch):
    from web.routers import charts

    monkeypatch.setattr(charts, "market_db_path", lambda _symbol: saved_market)
    daily = chart_history.load_chart_frame("TEST", "D", as_of="2026-11-30")
    derived.rebuild("TEST", saved_market)
    expected = periods.calendar_weeks(daily)
    with sqlite3.connect(saved_market) as conn:
        conn.execute("UPDATE candles SET high=999 WHERE timeframe='D' AND ts='2026-11-27 00:00:00'")
    derived.rebuild("TEST", saved_market)
    actual = charts._higher_timeframe("TEST", "D", daily)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_freq=False)
    assert actual.iloc[-1].high != 999


def test_weekly_view_does_not_mix_daily_snapshot_with_newer_source(saved_market, monkeypatch):
    daily = chart_history._read_stored("TEST", "D")
    expected = periods.calendar_weeks(daily, cutoff=pd.Timestamp("2026-12-01"))
    derived.rebuild("TEST", saved_market)
    original = chart_history._read_stored
    def read_then_update(symbol, timeframe):
        frame = original(symbol, timeframe)
        with sqlite3.connect(saved_market) as conn:
            conn.execute("UPDATE candles SET high=999 WHERE timeframe='D' AND ts='2026-11-27 00:00:00'")
        return frame
    monkeypatch.setattr(chart_history, "_read_stored", read_then_update)
    actual = chart_history.load_chart_frame("TEST", "W", as_of="2026-11-30")
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_freq=False)
    assert actual.iloc[-1].high != 999


@pytest.mark.parametrize("code", ["W", "M"])
def test_stored_closed_calendar_periods_match_original(saved_market, code):
    daily = chart_history._read_stored("TEST", "D")
    cutoff = pd.Timestamp("2026-12-02")
    expected = periods.calendar_weeks(daily, cutoff=cutoff) if code == "W" else chart_history.monthly_from_daily(daily, cutoff=cutoff)
    stored = derived.try_load("TEST", saved_market, code, cutoff)
    assert stored is not None
    pd.testing.assert_frame_equal(expected, stored[0], check_dtype=False, check_freq=False)


def test_stale_or_missing_store_falls_back_to_source(saved_market, monkeypatch):
    from web.routers.charts import _screen_notes

    monkeypatch.setattr(derived, "rebuild", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("нет записи")))
    actual = chart_history.load_chart_frame("TEST", "8H", as_of="2026-11-28")
    expected = periods.aggregate_hours(chart_history._read_stored("TEST", "1H"), 8, cutoff=pd.Timestamp("2026-11-29"))
    assert "не удалось подтвердить" in actual.attrs["derived_warning"]
    assert any("не удалось подтвердить" in note for note in _screen_notes("TEST", actual, "8H")["screen_notes"])
    actual.attrs.clear()
    pd.testing.assert_frame_equal(expected, actual)
