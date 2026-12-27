"""Диагностика периода М3 не должна переносить свежие параметры и смотреть будущие цены."""
from datetime import date, datetime, timedelta
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from market_data import portfolio_coverage as coverage
from market_data.snapshots import checksum, digest, encode
from research.m4_coverage import build
from tests.test_m1 import build_fixture, snapshot
from web.app import app
from web.routers import portfolio


def example():
    symbols, references = {}, {}
    for code in ("SBER", "GAZP"):
        rows = []
        for i in range(201):
            day = (date(2026, 12, 26) - timedelta(days=200-i)).isoformat()
            rows.append(dict(date=day, sessions=["5"] if i == 200 else ["3"], open=100, high=110,
                             low=99, close=104, valid=True, volume=800, value=70000, source="test",
                             trade_day="2026-12-28" if i >= 199 else day, start=None, end=None))
        symbols[code] = dict(rows=rows, absences=[], corporate={"verified_history": False}, limits=[])
        references[code] = dict(symbol=code, id=code, observed="2026-12-27T09:00", lot=1, tick=0.01,
                                status="A", board="TQBR")
    facts = dict(instruments={k:{} for k in symbols}, events=[
        dict(symbol="SBER", kind="lot", value=10, effective="2026-01-01", published="2025-12-30",
             id="lot-a", source="test"),
        dict(symbol="GAZP", kind="tick", value=0.01, effective="2026-12-24", published="2026-12-25T15:00",
             id="tick-b", source="test")])
    book = dict(observed="2026-12-27T10:00:00", snapshot="snapshot-1", symbols=symbols)
    return book, {"symbols":references}, facts


def publish(home):
    folder = snapshot(home, build_fixture(home))
    report = {"snapshot":folder.name}
    ref = digest(report)
    target = home / "reports" / ref
    target.mkdir(parents=True)
    (target / "report.json").write_bytes(encode(report))
    (home / "latest").write_text(ref, encoding="ascii")
    return folder


def test_calendar_day_and_trade_day_are_distinct():
    report = coverage.summarize(*example())
    assert report["common"] == 2 and len(report["rows"]) == 4
    assert report["sessions"] == {"3":1, "5":1}
    assert report["trade_days"] == report["multiple"] == report["beyond_cutoff"] == 1
    assert report["new_dates"] == 0 and report["unknown_trade_day"] == 0
    assert not {"open","high","low","close","pnl"}.intersection(report["rows"][0])


def test_late_announcement_and_card_do_not_fill_prior_dates():
    report = coverage.summarize(*example())
    a, b = report["coverage"]["SBER"], report["coverage"]["GAZP"]
    assert a["lot"] == 2 and a["tick"] == b["lot"] == 0
    assert b["tick"] == 1 and a["terms"] == b["terms"] == 0
    assert [r["lot"] for r in report["rows"] if r["symbol"] == "SBER"] == [10, 10]


def test_delayed_receipt_overrides_publication():
    book, sources, facts = example()
    facts["events"][0]["received"] = "2026-12-26T12:00"
    report = coverage.summarize(book, sources, facts)
    assert report["coverage"]["SBER"]["lot"] == 0


def test_unknown_session_mapping_and_trade_date_disagreement():
    book, sources, facts = example()
    row = book["symbols"]["GAZP"]["rows"][-1]
    row.update(sessions=["3"], trade_day="2026-12-29")
    report = coverage.summarize(book, sources, facts)
    assert report["unknown_trade_day"] == report["sessions"]["?"] == 1
    assert report["multiple"] == 0 and report["rows"][-1]["trade_day"] is None


def test_gap_resets_models_and_bad_volume_is_separate():
    book, sources, facts = example()
    rows = book["symbols"]["SBER"]["rows"]
    rows[-1]["volume"] = 0
    report = coverage.summarize(book, sources, facts)
    assert report["coverage"]["SBER"]["volume"] == 1 and report["common"] == 2
    rows[-2]["gap_before"] = True
    assert not coverage.summarize(book, sources, facts)["rows"]


def test_later_dates_count_only_once_without_reading_prices():
    book, sources, facts = example()
    book["observed"] = "2027-01-01T00:00"
    before = coverage.summarize(book, sources, facts)
    for item in book["symbols"].values():
        item["rows"].extend([{"date":"2026-12-29"},{"date":"2026-12-29"},{"date":"2027-01-01"}])
    book["symbols"]["SBER"]["rows"].append({"date":"2027-01-02"})
    changed = coverage.summarize(book, sources, facts)
    assert changed == before | {"new_dates":1}


def test_minute_diagnostic_rejects_missing_bad_duplicate_and_future_rows(tmp_path):
    market, _ = build_fixture(tmp_path)
    con = sqlite3.connect(market / "SBER.sqlite")
    try:
        with con:
            for day, volume, source in [(20,1,"ISS"), (20,2,"ISS"), (21,0,"ISS"), (22,2,"built-1"),
                                        (25,3,"ISS"), (26,4,"ISS"), (27,2,"ISS")]:
                con.execute("INSERT INTO candles VALUES('1M',?, ?,101,96,100,?,500,?)",
                            (f"2026-12-{day} 10:00:00", 99 if day == 25 else 100, volume, source))
    finally:
        con.close()
    marks = coverage.minute_marks(market, "SBER")
    assert marks == {"2026-12-20":None, "2026-12-21":None, "2026-12-22":None,
                     "2026-12-25":99, "2026-12-26":100}
    report = coverage.summarize(*example(), marks={"SBER":marks})
    assert report["coverage"]["SBER"]["minutes"] == 2
    assert report["coverage"]["SBER"]["different"] == 1
    assert report["coverage"]["GAZP"]["minutes"] == 0
    assert all(r["different_at_1000"] is None for r in report["rows"] if r["symbol"] == "GAZP")


def test_missing_or_damaged_snapshot_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("INVESTOR_M1_HOME", str(tmp_path))
    client = TestClient(app)
    assert client.get("/portfolio/data").status_code == 404
    folder = publish(tmp_path)
    with pytest.raises(ValueError, match="будущим"):
        coverage.inspect(tmp_path, clock=lambda: datetime(2026,12,26))
    (folder / "iss.json").write_text("{}", encoding="utf8")
    assert client.get("/portfolio/data").status_code == 503
    assert client.get("/portfolio").status_code == 200


def test_reject_changed_pointer(tmp_path, monkeypatch):
    folder = publish(tmp_path)
    responses = iter([folder, tmp_path / "another"])
    monkeypatch.setattr(coverage, "published", lambda _: next(responses))
    with pytest.raises(ValueError, match="сменилась"):
        coverage.inspect(tmp_path, clock=lambda: datetime(2026,12,29))


def test_explicit_page_only_and_offline_build(tmp_path, monkeypatch):
    publish(tmp_path)
    monkeypatch.setenv("INVESTOR_M1_HOME", str(tmp_path))
    def check(home):
        return coverage.inspect(home, clock=lambda: datetime(2026,12,29))
    monkeypatch.setattr(portfolio, "inspect_inputs", check)
    monkeypatch.setattr("research.m4_coverage.inspect", check)
    client = TestClient(app)
    assert 'href="/portfolio/data"' in client.get("/portfolio").text
    page = client.get("/portfolio/data")
    assert page.status_code == 200 and "Нет общих дат" in page.text
    assert "no-store" in page.headers["cache-control"]
    out = build(tmp_path, tmp_path/"exports")
    assert out == build(tmp_path, tmp_path/"exports")
    assert "/static/" not in (out/"index.html").read_text(encoding="utf8")
    assert not (out/"dates.csv").exists()
    checks = json.loads((out/"checksums.json").read_bytes())
    assert all(checksum(out / name) == key for name, key in checks.items())
    report = json.loads((out/"coverage.json").read_bytes())
    proof = report.pop("proof")
    assert proof in page.text and digest(report) == proof


def test_lab_does_not_start_a_scan_or_require_market_data(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Экран М4 не должен запускать проверку М1")
    monkeypatch.setattr(portfolio, "inspect_inputs", forbidden)
    client = TestClient(app)
    assert client.get("/portfolio").status_code == 200
    assert client.get("/api/m4/examples").status_code == 200
