"""Scheduled MOEX refresh keeps later bars and does not start a missing minute history."""
import importlib.util
import sqlite3
from pathlib import Path

import pandas as pd


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "data" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_moscow_slots_shift_to_this_pc_clock():
    refresh = load_script("moex_refresh")
    assert refresh.local_clock_for_moscow("13:00", local_offset_hours=4) == "14:00"
    assert refresh.local_clock_for_moscow("18:00", local_offset_hours=4) == "19:00"
    assert refresh.local_clock_for_moscow("02:00", local_offset_hours=4) == "03:00"
    assert refresh.local_clock_for_moscow("13:00", local_offset_hours=3) == "13:00"


def test_minute_refresh_appends_and_keeps_a_later_bar(tmp_path, monkeypatch):
    markets = load_script("load_markets")
    monkeypatch.setattr(markets, "OUT_DIR", tmp_path)
    path = tmp_path / "SBER.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(markets.DDL)
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("1M", "2026-12-18 23:49:00", 10, 11, 9, 10, 2, 20, "старый"),
        )
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("1M", "2026-12-21 10:00:00", 11, 12, 10, 11, 3, 30, "уже позже"),
        )
        conn.execute(
            "INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("10M", "2026-12-18 23:40:00", 10, 11, 9, 10, 2, 20, "старый"),
        )
    monkeypatch.setattr(markets, "primary_board", lambda _ticker: {})
    monkeypatch.setattr(markets, "candle_url", lambda _board, _ticker: "fixture")

    def fake_span(_url, interval, start_from, till, by_day=False):
        assert by_day is True
        assert start_from == "2026-12-18"
        assert till == "2026-12-20"
        stamp = "2026-12-19 10:00:00" if interval == 1 else "2026-12-19 10:00:00"
        return pd.DataFrame({
            "ts": [pd.Timestamp(stamp)],
            "open": [10.0], "high": [11.0], "low": [9.0], "close": [10.5],
            "volume": [0.0], "value": [15.0],
        })

    monkeypatch.setattr(markets, "fetch_span", fake_span)
    report = markets.refresh_short_intervals("SBER", till="2026-12-20", start_from="2026-12-18")
    assert report["added"]["1M"] == 1
    assert report["added"]["10M"] == 1
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT ts, volume, value FROM candles WHERE timeframe='1M' ORDER BY ts"
        ).fetchall()
    assert rows[0][0] == "2026-12-18 23:49:00"
    assert rows[1] == ("2026-12-19 10:00:00", 0.0, 15.0)
    assert rows[2][0] == "2026-12-21 10:00:00"


def test_missing_minute_series_is_not_downloaded(tmp_path, monkeypatch):
    markets = load_script("load_markets")
    monkeypatch.setattr(markets, "OUT_DIR", tmp_path)
    path = tmp_path / "SBER.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(markets.DDL)
    monkeypatch.setattr(markets, "primary_board", lambda _ticker: {})
    monkeypatch.setattr(markets, "candle_url", lambda _board, _ticker: "fixture")
    monkeypatch.setattr(markets, "fetch_span", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("сеть")))
    report = markets.refresh_short_intervals("SBER", till="2026-12-20")
    assert report["added"] == {"10M": 0, "1M": 0}
    assert report["ends"] == {"10M": None, "1M": None}
