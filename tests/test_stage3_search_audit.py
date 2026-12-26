import sqlite3

import pandas as pd
import pytest

from research.stage3_search_audit import audit


def test_short_audit_reads_snapshot_and_keeps_weekends(tmp_path):
    path = tmp_path / "SBER.sqlite"
    dates = pd.date_range("2026-08-01", periods=80, freq="D")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE candles(timeframe TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        conn.executemany("INSERT INTO candles VALUES(?,?,?,?,?,?,?)",
                         [("D", str(stamp), 100. + i, 101. + i, 99. + i, 100. + i, 1.)
                          for i, stamp in enumerate(dates)])
    before = path.read_bytes()
    result = audit(path, "SBER", 80)
    assert result["bars"] == 80
    assert result["weekend_daily_bars"] == sum(d.day_of_week >= 5 for d in dates)
    assert result["main_inspected"] <= result["inspect_cap"]
    assert result["recent_inspected"] <= result["inspect_cap"]
    assert path.read_bytes() == before


def test_audit_rejects_long_history(tmp_path):
    with pytest.raises(ValueError, match="от 80 до 150"):
        audit(tmp_path / "not-opened.sqlite", "SBER", 151)
