"""Расписание рынка и свечи инструмента не подменяют друг друга."""
from datetime import date
import hashlib
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from market_sessions.calendar import compare_day, load_evidence, session_for
from market_sessions.history import compare_history


def make_db(path):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE candles (ts TEXT, timeframe TEXT, close REAL, volume REAL DEFAULT 1)")
        conn.executemany("INSERT INTO candles(ts,timeframe,close) VALUES (?, 'D', ?)", [
            ("2026-11-04 00:00:00", 100),
            ("2026-11-07 00:00:00", 101),
            # Специально спорная дата: строка не должна удаляться.
            ("2026-11-28 00:00:00", 102),
            ("2026-12-06 00:00:00", 103),
        ])


@pytest.mark.parametrize("market", ["stock", "futures"])
@pytest.mark.parametrize("day, expected", [
    ("2026-11-04", "open"), ("2026-11-07", "open"), ("2026-11-08", "open"),
    ("2026-11-28", "closed"), ("2026-11-29", "closed"),
    ("2026-12-05", "open"), ("2026-12-06", "open"), ("2026-12-31", "closed"),
])
def test_announced_sessions_and_index_are_separate(market, day, expected):
    evidence = load_evidence()
    day = date.fromisoformat(day)
    assert session_for(evidence, market, day)["status"] == expected
    index_expected = "open" if day.isoformat() in {
        "2026-11-04", "2026-11-07", "2026-11-08", "2026-12-05", "2026-12-06"
    } else "unknown"
    assert session_for(evidence, "index", day)["status"] == index_expected


def test_special_hours_and_trade_date_are_not_guessed():
    evidence = load_evidence()
    day = date(2026, 11, 4)
    stock = session_for(evidence, "stock", day)
    futures = session_for(evidence, "futures", day)
    assert (stock["start"], stock["end"]) == ("09:50", "19:00")
    assert (futures["start"], futures["end"]) == ("09:50", "23:50")
    assert stock["trading_date"] == futures["trading_date"] == "2026-11-05"
    index_day = session_for(evidence, "index", day)
    assert index_day["status"] == "open" and index_day["start"] is None
    assert session_for(evidence, "index", date(2026, 11, 7))["start"] == "10:00"
    assert session_for(evidence, "stock", date(2026, 10, 5))["status"] == "unknown"


def test_incomplete_observation_does_not_prove_missing_trade():
    assert compare_day({"status": "open"}, 0, True) == "no_bar_on_scheduled_day"
    assert compare_day({"status": "open"}, 0, False) == "outside_observed_range"
    assert compare_day({"status": "closed"}, 1, True) == "review_date_mapping"
    assert compare_day({"status": "unknown"}, 0, True) == "no_bar_schedule_unknown"


def test_conflicting_evidence_and_complementary_details(tmp_path):
    evidence_path = tmp_path / "evidence.json"
    data = json.loads((load_evidence.__defaults__[0]).read_text(encoding="utf-8"))
    data["entries"].append({"dates": ["2026-11-04"], "markets": ["stock"],
                            "status": "open", "start": "09:50", "end": "19:00",
                            "sources": ["november"]})
    evidence_path.write_text(json.dumps(data), encoding="utf-8")
    assert session_for(load_evidence(evidence_path), "stock", date(2026, 11, 4))["trading_date"] == "2026-11-05"
    data["entries"][-1] = {"dates": ["2026-11-04"], "markets": ["stock"],
                           "status": "closed", "sources": ["november"]}
    evidence_path.write_text(json.dumps(data), encoding="utf-8")
    assert session_for(load_evidence(evidence_path), "stock", date(2026, 11, 4))["status"] == "conflict"


def test_rejects_untrusted_source_and_bad_hours(tmp_path):
    evidence_path = tmp_path / "evidence.json"
    data = json.loads((load_evidence.__defaults__[0]).read_text(encoding="utf-8"))
    data["sources"]["november"]["url"] = "https://example.org/"
    evidence_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_evidence(evidence_path)
    data["sources"]["november"]["url"] = "https://www.moex.com/n104837"
    data["entries"][0]["end"] = "12:00+03:00"
    evidence_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_evidence(evidence_path)


def test_history_is_read_only_and_distinguishes_all_cases(tmp_path):
    path = tmp_path / "SBER.sqlite"
    make_db(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    report = compare_history(path, "SBER", date(2026, 11, 3), date(2026, 12, 7), load_evidence())
    days = {item["date"]: item for item in report["days"]}
    assert days["2026-11-03"]["observation"] == "outside_observed_range"
    assert days["2026-11-04"]["observation"] == "bar_present"
    assert days["2026-11-08"]["observation"] == "no_bar_on_scheduled_day"
    assert days["2026-11-28"]["observation"] == "review_date_mapping"
    assert days["2026-11-29"]["observation"] == "no_bar_on_closed_day"
    assert days["2026-12-05"]["observation"] == "no_bar_on_scheduled_day"
    assert days["2026-12-06"]["observation"] == "bar_present"
    assert days["2026-12-07"]["observation"] == "outside_observed_range"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    index = compare_history(path, "IMOEX2", date(2026, 11, 4), date(2026, 11, 4), load_evidence())
    assert index["market"] == "index" and index["days"][0]["session"]["start"] is None
    known_gap = compare_history(path, "T", date(2026, 11, 7), date(2026, 11, 8), load_evidence())
    assert known_gap["days"][0]["known_iss_source"] is None
    assert known_gap["days"][1]["known_iss_source"]["id"] == "iss-t-2026-11-weekend"


def test_web_route_range_validation_and_same_observations(tmp_path, monkeypatch):
    from web.app import app
    from web.routers import calendar

    path = tmp_path / "SBER.sqlite"
    make_db(path)
    monkeypatch.setattr(calendar, "market_db_path", lambda symbol: path)
    client = TestClient(app)
    assert client.get("/calendar").status_code == 200
    response = client.get("/api/calendar/SBER?start=2026-11-04&end=2026-11-08")
    assert response.status_code == 200
    assert response.json()["days"][-1]["observation"] == "no_bar_on_scheduled_day"
    assert client.get("/api/calendar/SBER?start=2026-12-06&end=2026-11-04").status_code == 400
    assert client.get("/api/calendar/SBER?start=2025-01-01&end=2026-12-31").status_code == 400
    assert client.get("/api/calendar/SBER?start=9999-12-30&end=9999-12-31").status_code == 400
    assert client.get("/api/calendar/NOPE?start=2026-11-04&end=2026-11-08").status_code == 404


def test_known_gap_warning_is_limited_to_observed_prefix_and_disappears_after_repair(tmp_path):
    import pandas as pd
    from market_sessions.known_gaps import known_gap_notes

    path = tmp_path / "T.sqlite"
    make_db(path)
    past = pd.DataFrame({"close": [1, 1]}, index=pd.to_datetime(["2026-11-01", "2026-11-06"]))
    later = pd.DataFrame({"close": [1, 1]}, index=pd.to_datetime(["2026-11-01", "2026-11-09"]))
    assert known_gap_notes("T", past, path) == []
    assert known_gap_notes("SBER", later, path) == []
    assert "07.11.2026" in known_gap_notes("T", later, path)[0]
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE candles SET volume=1517296 WHERE timeframe='D' AND ts LIKE '2026-11-07%'")
        conn.execute("INSERT INTO candles VALUES ('2026-11-08 00:00:00', 'D', 1.0, 774321)")
        for day, volume in (("2026-11-07", 1517296), ("2026-11-08", 774321)):
            for hour in range(9, 19):
                conn.execute("INSERT INTO candles VALUES (?, '1H', 1.0, ?)",
                             (f"{day} {hour:02}:00:00", volume if hour == 9 else 0))
    assert known_gap_notes("T", later, path) == []
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE candles SET volume=volume-1 WHERE timeframe='1H' AND ts='2026-11-07 09:00:00'")
    assert "07.11.2026" in known_gap_notes("T", later, path)[0]


def test_announced_full_year_weekends_and_holidays_are_explicit(tmp_path):
    from research.build_session_evidence_2026 import build

    path = tmp_path / "calendar.json"
    path.write_text(json.dumps(build(), ensure_ascii=False), encoding="utf-8")
    evidence = load_evidence(path)
    assert json.loads(load_evidence.__defaults__[0].read_text(encoding="utf-8")) == build()
    for day, expected in [
        ("2026-01-01", "closed"), ("2026-01-05", "open"), ("2026-01-07", "closed"),
        ("2026-02-14", "closed"), ("2026-02-23", "open"), ("2026-03-14", "open"),
        ("2026-05-01", "open"), ("2026-05-09", "closed"), ("2026-06-12", "open"),
        ("2026-11-27", "open"), ("2026-11-28", "closed"), ("2026-12-05", "open"),
        ("2026-12-30", "open"), ("2026-12-31", "closed"), ("2027-01-02", "unknown"),
    ]:
        assert session_for(evidence, "stock", date.fromisoformat(day))["status"] == expected
    assert session_for(evidence, "stock", date(2026, 11, 4))["end"] == "19:00"
    assert session_for(evidence, "futures", date(2026, 11, 4))["end"] == "23:50"
    assert session_for(evidence, "index", date(2026, 11, 7))["start"] == "10:00"
    assert session_for(evidence, "index", date(2026, 11, 28))["status"] == "unknown"
    assert session_for(evidence, "index", date(2026, 5, 1))["status"] == "unknown"
