from analysis import data_times
import pandas as pd
from web.routers import charts
from fastapi.testclient import TestClient
from web.app import app


def test_missing_derived_period_does_not_claim_daily_tail(monkeypatch, tmp_path):
    # Изолируем путь к производным данным: дневная база не заменяет 8H.
    monkeypatch.setattr(data_times, "__file__", str(tmp_path / "analysis" / "data_times.py"))
    assert data_times._saved_tail("SBER", "8H") == (None, None)


def test_calculation_time_belongs_to_exact_higher_slice(monkeypatch):
    history = pd.DataFrame({k: [10.] for k in ("open", "high", "low", "close", "volume")}, index=pd.to_datetime(["2026-12-21"]))
    first = pd.DataFrame({k: [20.] for k in ("open", "high", "low", "close", "volume")}, index=pd.to_datetime(["2026-12-20"]))
    second = first.copy()
    second.iloc[0, 0] = 21.
    key = charts._analysis_key("SBER", "D", history, higher=first)
    monkeypatch.setattr(charts, "_ANALYSIS_TIMING", {key: {"_calculated_at": "2026-12-22 10:00", "_from_cache": True}})
    monkeypatch.setattr(charts, "series_times", lambda *_args, **_kwargs: {})
    result = charts._analysis_timing("SBER", "D", history, first)
    assert result["calculated_at"] == "2026-12-22 10:00"
    missing = charts._analysis_timing("SBER", "D", history, second)
    assert missing["calculated_at"] is None
    assert missing["from_cache"] is None
    assert missing["calculation_time_known"] is False


def test_frozen_symbol_cannot_start_demo_analysis(monkeypatch):
    monkeypatch.setattr(charts, "analyze", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("analysis started")))
    client = TestClient(app)
    assert client.get("/chart/X5/data?demo=1").status_code == 404
    assert client.get("/chart/X5/candles?demo=1").status_code == 404


def test_aware_confirmation_uses_moscow_time():
    from analysis.market_periods import last_bar_is_open, intraday_cutoff, closed_daily
    frame = pd.DataFrame({"confirmed_at": [pd.Timestamp("2026-12-18T08:00:00+00:00")]},
                         index=pd.to_datetime(["2026-12-18 10:00"]))
    assert last_bar_is_open(frame, "1H", now="2026-12-18 10:59")
    assert not last_bar_is_open(frame, "1H", now="2026-12-18 11:00")
    now = pd.Timestamp("2026-12-18T21:00:00+00:00")
    assert intraday_cutoff("2026-12-18", now=now) == pd.Timestamp("2026-12-19 00:00")
    daily = pd.DataFrame({"close": [10.]}, index=pd.to_datetime(["2026-12-18"]))
    assert len(closed_daily(daily, now=now)) == 1


def test_home_cache_key_tracks_day_and_wal(monkeypatch, tmp_path):
    import importlib
    module = importlib.import_module("web.app")
    from analysis import history, market_periods
    monkeypatch.setattr(history, "MARKET_DIR", tmp_path)
    monkeypatch.setattr(module, "_HOME_TICKERS", ("SBER",))
    now = [pd.Timestamp("2026-12-18 23:59")]
    monkeypatch.setattr(market_periods, "moscow_now", lambda: now[0])
    path = tmp_path / "SBER.sqlite"
    path.write_bytes(b"base")
    initial = module._instrument_cache_key()
    wal = tmp_path / "SBER.sqlite-wal"
    wal.write_bytes(b"pending")
    assert module._instrument_cache_key() != initial
    before_midnight = module._instrument_cache_key()
    now[0] = pd.Timestamp("2026-12-19 00:00")
    assert module._instrument_cache_key() != before_midnight


def test_current_and_archive_protocols_are_not_confused():
    from analysis.versions import current_versions, archive_versions
    from analysis.scenario_timeline import LIVE_POLICY
    assert current_versions()["statistical_protocol_version"] == LIVE_POLICY
    assert archive_versions()["statistical_protocol_version"] == "UNKNOWN"
