"""Проверка отдельной версии базы без записи в исходную."""
import hashlib
import json
import sqlite3

import pytest

from research.stage_t_weekend_snapshot import stage_copy, validated_rows


def iss_payload(interval):
    columns = ["open", "close", "high", "low", "value", "volume", "begin", "end"]
    rows = []
    for day, price in (("2026-11-07", 100.0), ("2026-11-08", 110.0)):
        begin = day + (" 00:00:00" if interval == "D" else " 10:00:00")
        rows.append([price, price + 1, price + 2, price - 1, 1000, 10, begin, begin])
    return json.dumps({"candles": {"columns": columns, "data": rows}}).encode()


def original_db(path):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany("INSERT INTO meta VALUES (?,?)", [
            ("ticker", "T"), ("engine", "stock"), ("market", "shares"),
            ("counts", json.dumps({"D": 1, "1H": 1, "4H": 1})),
            ("quality", json.dumps({"D": {"bars": 1}, "1H": {"bars": 1}})),
        ])
        conn.execute("CREATE TABLE candles (timeframe TEXT, ts TEXT, open REAL, high REAL, low REAL, "
                     "close REAL, volume REAL, value REAL, source TEXT, PRIMARY KEY(timeframe,ts))")
        conn.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)", [
            ("D", "2026-11-06 00:00:00", 99, 100, 98, 99, 10, 1000, "ISS"),
            ("1H", "2026-11-06 10:00:00", 99, 100, 98, 99, 10, 1000, "ISS"),
            ("4H", "2026-11-06 10:00:00", 99, 100, 98, 99, 10, 1000, "ISS"),
            ("10M", "2026-11-07 10:00:00", 100, 102, 99, 101, 10, 1000, "ISS"),
            ("10M", "2026-11-08 10:00:00", 110, 112, 109, 111, 10, 1000, "ISS"),
        ])


def test_daily_and_hourly_must_agree():
    daily, hourly = validated_rows(iss_payload("D"), iss_payload("1H"))
    assert len(daily) == len(hourly) == 2
    bad = json.loads(iss_payload("1H"))
    bad["candles"]["data"][0][5] = 11
    with pytest.raises(ValueError, match="не совпали"):
        validated_rows(iss_payload("D"), json.dumps(bad).encode())


def test_snapshot_is_separate_and_original_is_unchanged(tmp_path):
    source = tmp_path / "source.sqlite"
    target = tmp_path / "candidate.sqlite"
    original_db(source)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    daily, hourly = validated_rows(iss_payload("D"), iss_payload("1H"))
    report = stage_copy(source, target, daily, hourly)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert report["counts_after"]["D"] == 3
    assert report["counts_after"]["1H"] == 3
    assert report["counts_after"]["10M"] == report["counts_before"]["10M"]
    assert report["counts_after"]["4H"] == report["counts_before"]["4H"]
    assert all(item["ohlcv_agrees"] for item in report["local_ten_minute_checks"])
    with sqlite3.connect(target) as conn:
        assert conn.execute("select count(*) from candles where timeframe='D'").fetchone()[0] == 3
        assert json.loads(conn.execute("select value from meta where key='counts'").fetchone()[0])["D"] == 3
    with pytest.raises(FileExistsError):
        stage_copy(source, target, daily, hourly)


def test_snapshot_refuses_disagreement_with_existing_ten_minute_data(tmp_path):
    source = tmp_path / "source.sqlite"
    original_db(source)
    with sqlite3.connect(source) as conn:
        conn.execute("UPDATE candles SET volume=9 WHERE timeframe='10M' AND ts LIKE '2026-11-07%'")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    daily, hourly = validated_rows(iss_payload("D"), iss_payload("1H"))
    with pytest.raises(ValueError, match="10-минутные"):
        stage_copy(source, tmp_path / "candidate.sqlite", daily, hourly)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
