"""The minute and daily loaders apply the same candle validity rules."""
import importlib.util
import sqlite3
from pathlib import Path

import pandas as pd
import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "data" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loaders_clean_candles_and_keep_their_ordering(monkeypatch):
    markets = load_script("load_markets")
    minutes = load_script("load_minutes")
    columns = ["begin", "open", "high", "low", "close", "volume"]
    rows = [
        ["2026-12-18 12:00", 10, 12, 9, 11, 5],
        ["2026-12-18 10:00", 10, 12, 9, 11, 0],
        ["2026-12-18 12:00", 10, 13, 9, 12, 6],  # last duplicate wins
        ["2026-12-18 09:00", 10, 12, 9, 11, 4],
        ["2026-12-18 11:00", 10, 8, 9, 10, 1],   # invalid range
        ["2026-12-18 13:00", 10, 12, 9, 11, -1],  # negative volume
        ["2026-12-18 14:00", "bad", 12, 9, 11, 1],
        ["2026-12-19 10:00", 10, 12, 9, 11, 1],   # after cutoff
    ]
    monkeypatch.setattr(markets, "PAGE", 4)
    monkeypatch.setattr(markets.time, "sleep", lambda _: None)
    monkeypatch.setattr(markets, "iss_get", lambda _url, params: {
        "candles": {"columns": columns, "data": rows[params["start"]:params["start"] + 4]}
    })

    daily = markets.fetch_interval("unused", 24, "2026-12-18")
    minute = minutes.clean_page(rows, columns)
    assert daily["ts"].dt.hour.tolist() == [9, 10, 12]
    assert minute["ts"].dt.hour.tolist() == [10, 12, 9]
    assert daily["volume"].tolist() == [4, 0, 6]
    assert minute["volume"].tolist() == [0, 6, 4]
    assert daily["value"].isna().all() and minute["value"].isna().all()
    pd.testing.assert_frame_equal(daily, minute.sort_values("ts").reset_index(drop=True))


def test_hourly_groups_keep_partial_runs_and_missing_value(monkeypatch):
    markets = load_script("load_markets")
    monkeypatch.setattr(markets, "moscow_now", lambda: pd.Timestamp("2026-12-20"))
    times = pd.to_datetime([
        "2026-12-11 09:00", "2026-12-11 10:30",  # 30-minute break is not joined
        "2026-12-11 12:01", "2026-12-11 13:01",  # another break, then consecutive hours
        "2026-12-11 14:01", "2026-12-11 15:01", "2026-12-11 16:01",
        "2026-12-12 10:00", "2026-12-12 11:00",
    ])
    hourly = pd.DataFrame({
        "ts": times, "open": range(1, 10), "high": range(2, 11),
        "low": range(0, 9), "close": range(1, 10), "volume": [1] * 9,
        "value": [1, 2, 3, None, 5, 6, 7, 8, 9],
    })
    two = markets.group_hours(hourly, 2)
    four = markets.group_hours(hourly, 4)
    assert two["ts"].tolist() == list(times[[0, 1, 2, 4, 6, 7]])
    assert two["source_hours"].tolist() == [1, 1, 2, 2, 1, 2]
    assert pd.isna(two.iloc[2]["value"])
    assert four["ts"].tolist() == list(times[[0, 1, 2, 6, 7]])
    assert four.iloc[2]["open"] == 3 and four.iloc[2]["close"] == 6
    assert four.iloc[2]["volume"] == 4 and pd.isna(four.iloc[2]["value"])
    assert two["source_hours"].sum() == four["source_hours"].sum() == len(hourly)


def test_initial_load_refuses_to_replace_existing_database(tmp_path, monkeypatch):
    markets = load_script("load_markets")
    monkeypatch.setattr(markets, "OUT_DIR", tmp_path)
    path = tmp_path / "SBER.sqlite"
    path.write_bytes(b"valuable-existing-database")
    monkeypatch.setattr(markets, "primary_board", lambda _ticker: pytest.fail("Сеть не должна вызываться"))
    with pytest.raises(FileExistsError):
        markets.load_ticker("SBER")
    assert path.read_bytes() == b"valuable-existing-database"


def test_refresh_preserves_existing_derived_and_minute_rows(tmp_path, monkeypatch):
    markets = load_script("load_markets")
    monkeypatch.setattr(markets, "OUT_DIR", tmp_path)
    path = tmp_path / "SBER.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(markets.DDL)
        for tf in ("1H", "D", "2H", "4H", "1M"):
            conn.execute("INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (tf, "2026-12-17 10:00:00", 10, 11, 9, 10, 2, 20, "старый источник"))
    monkeypatch.setattr(markets, "primary_board", lambda _ticker: {})
    monkeypatch.setattr(markets, "candle_url", lambda _board, _ticker: "fixture")
    new = pd.DataFrame({"ts": [pd.Timestamp("2026-12-18 10:00")], "open": [11.], "high": [12.],
                        "low": [10.], "close": [11.], "volume": [3.], "value": [33.]})
    monkeypatch.setattr(markets, "fetch_interval", lambda *_args, **_kwargs: new.copy())
    report = markets.refresh_ticker("SBER", till="2026-12-18")
    assert report["added_daily"] == report["added_hourly"] == 1
    with sqlite3.connect(path) as conn:
        old = conn.execute("SELECT timeframe, ts, source FROM candles WHERE timeframe IN ('2H','4H','1M') ORDER BY timeframe").fetchall()
    assert old == [(tf, "2026-12-17 10:00:00", "старый источник") for tf in ("1M", "2H", "4H")]
