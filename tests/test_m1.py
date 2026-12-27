from copy import deepcopy
from datetime import date, datetime
from decimal import Decimal
import json
import sqlite3

import pytest

from market_data import events as ev, snapshots as snap
from market_data.inventory import inventory
from market_data.sources import history
from market_data.view import adjustments, assess, closed_months, materialize, reconcile, view_at


def candle(day, price=100, **kwargs):
    return dict({"date": day, "open": price, "high": price+1, "low": price-1, "close": price,
                 "volume": 4, "value": 400., "valid": True}, **kwargs)


def event(kind, value=1, **kwargs):
    return dict({"symbol": "SBER", "kind": kind, "id": kind, "effective": "2025-10-03",
                 "value": value, "published": "2025-10-01", "source": "fixture"}, **kwargs)


def test_lot_and_tick_are_versioned_without_future_parameters():
    facts = json.loads((snap.ROOT / "market_data/evidence.json").read_bytes())
    current = {"symbol": "SBER", "id": "RU0009029540", "status": "A", "observed": "2026-12-27",
               "lot": 1, "tick": .01}
    def values(day):
        visible = ev.visible_events(facts["events"], "SBER", day, reconstruct=True)
        return ev.registry(current, {}, visible, day)["current"]
    assert values("2025-07-21T20:24:59")["fields"]["lot"] is None
    old = values("2025-07-31")
    assert old["until"] == "2025-08-01" and old["fields"]["lot"] == 10 and old["fields"]["tick"] is None
    assert values("2025-08-01")["fields"]["lot"] == 1
    assert values("2026-12-27")["fields"]["tick"] == .01
    assert values("2022-03-20")["fields"]["state"] == "suspended"
    assert values("2022-03-24")["fields"]["state"] == "active"


def test_issuer_code_suspension_and_delisting_keep_identity():
    base = {"symbol": "SBER", "id": "id", "observed": "2027-01-01"}
    events = [event(kind, value, effective=f"2025-10-0{i}") for i, (kind, value) in enumerate([
        ("listing", 1), ("rename", "TEST"), ("tick", "0.1"), ("suspension", 1),
        ("resume", 1), ("delist", 1)], 1)]
    periods = ev.registry(base, {}, events, "2025-10-07")["periods"]
    assert [p["fields"]["state"] for p in periods[-3:]] == ["suspended", "active", "delisted"]
    assert {p["fields"]["id"] for p in periods} == {"id"}
    assert periods[-1]["fields"]["symbol"] == "TEST" and periods[0]["fields"]["symbol"] == "SBER"


def test_dividend_announcement_record_credit_no_double_count():
    dividend = event("dividend", "10.10", record="2025-10-05", credit="2025-10-10",
                     credit_observed="2025-10-11", received="2025-10-02")
    def visible(day):
        return ev.visible_events([dividend], "SBER", day)
    assert not visible("2025-10-01")
    assert visible("2025-10-03")[0]["credit"] is None
    assert visible("2025-10-10")[0]["credit"] is None
    def holding(day):
        return ev.entitlement(visible(day), day, shares=2, levels=[], rights={"dividend": 2})
    assert holding("2025-10-04")["total"] == 0
    due = holding("2025-10-05")
    cash = holding("2025-10-11")
    assert due["receivable"] == cash["cash"] == cash["total"] == Decimal("20.20")
    assert cash["receivable"] == due["cash"] == 0
    assert ev.entitlement([dividend], "2025-10-11", shares=2, levels=[], rights={})["total"] == 0
    with pytest.raises(ValueError):
        ev.entitlement([dividend]*2, "2025-10-11", shares=2, levels=[], rights={})


def test_late_event_revisions_do_not_rewrite_previous_results():
    old = event("dividend", "2", record="2025-10-04", received="2025-10-02")
    later = dict(old, received="2025-10-05", value="3")
    assert ev.visible_events([later, old], "SBER", "2025-10-04")[0]["value"] == "2"
    assert ev.visible_events([later, old], "SBER", "2025-10-04", reconstruct=True)[0]["value"] == "2"
    assert ev.visible_events([later, old], "SBER", "2025-10-05")[0]["value"] == "3"
    assert ev.visible_events([dict(later, cancelled=True), old], "SBER", "2025-10-05") == []
    with pytest.raises(ValueError):
        ev.visible_events([old, dict(old, value=10)], "SBER", "2025-10-03")


def test_corrections_require_unique_events_and_confirmed_payments():
    first = event("dividend", "4", record="2025-10-04", credit="2025-10-09")
    rows = [candle("2025-10-02"), candle("2025-10-03")]
    with pytest.raises(ValueError):
        adjustments(rows, [first, first])
    with pytest.raises(ValueError):
        adjustments(rows, [first, event("split", 2, symbol="GAZP")])
    with pytest.raises(ValueError):
        adjustments(rows[::-1], [])
    for item in (first, dict(first, credit_observed="2025-10-11")):
        due = ev.entitlement([item], "2025-10-10", shares=10, levels=[], rights={"dividend": 3})
        assert due["receivable"] == 12 and due["cash"] == 0


def test_split_and_dividend_preserve_raw_prices_and_capital():
    split = event("split", 10)
    dividend = event("dividend", 2, effective="2025-10-04", record="2025-10-05")
    rows = [candle("2025-10-02", 100), candle("2025-10-03", 10), candle("2025-10-04", 8)]
    before = deepcopy(rows)
    result = adjustments(rows, [split, dividend])
    assert rows == before and [r["adjusted_return"] for r in result] == [None, 0, 0]
    assert result[-1]["price_return"] == -.2
    pos = ev.entitlement([split], "2025-10-03", shares=3, levels=[100, 90], rights={})
    assert pos["shares"] == 30 and pos["levels"] == [10, 9]
    assert pos["shares"] * pos["levels"][0] == 300
    assert adjustments(rows[:1]+rows[2:], [split])[-1]["reason"] == "gap"
    assert adjustments(rows, [split, dict(dividend, effective=split["effective"])])[1]["reason"] == "ambiguous_basis"


@pytest.mark.parametrize("bad", [event("lot", 1.5), event("tick", -1), event("split", 0),
                                 event("dividend", "NaN", record="2025-10-05"),
                                 event("dividend", 4, record="2025-10-02"), event("lot", symbol="IMOEX2")])
def test_reject_invalid_events(bad):
    with pytest.raises(ValueError):
        ev.validate(bad)


def test_month_closed_only_and_missing_turnover():
    bars = [candle("2026-11-29", value=None), candle("2026-11-30", price=102), candle("2026-12-01", price=109)]
    assert closed_months(bars, "2026-11-30T23:59:59") == []
    month, = closed_months(bars, "2026-12-31T23:59:59")
    assert month["close"] == 102 and month["value"] is None
    assert closed_months(bars, "2027-01-01")[-1]["close"] == 109


def test_calendar_conflicts_and_publication_guard():
    calendar = {"index": {("stock", "2026-12-26"): [{"status":"closed", "sources":["s"]}]},
                "sources": {"s":{"published_on":"2026-12-21"}}}
    security = {"sessions":{"5":{"2026-12-26":"2026-12-28"}}, "no_quotes":{}}
    day = date(2026,12,26)
    assert reconcile("SBER", day, security, calendar, datetime(2026,12,27))["conflict"]
    assert reconcile("SBER", day, security, calendar, datetime(2026,12,20))["planned"] == "unknown"
    assert not reconcile("IMOEX2", day, security, calendar, datetime(2026,12,27))["conflict"]


def build_fixture(tmp_path):
    market = tmp_path / "markets"
    market.mkdir()
    data = {"symbols": {}, "observed": "2026-12-25"}
    for symbol in snap.SYMBOLS:
        index = symbol == "IMOEX2"
        board = "SNDX" if index else "TQBR"
        conn = sqlite3.connect(market / f"{symbol}.sqlite")
        conn.execute("CREATE TABLE meta(key,value)")
        conn.execute("CREATE TABLE candles(timeframe,ts,open,high,low,close,volume,value,source)")
        conn.executemany("INSERT INTO meta VALUES (?,?)", dict(ticker=symbol, engine="stock",
                        market="index" if index else "shares", board=board).items())
        for day in (25,26,27):
            conn.execute("INSERT INTO candles VALUES ('D',?,99,102,98,100,?,?,'ISS')",
                         (f"2026-12-{day} 00:00:00", 0 if index else 2, 1050))
        conn.commit()
        conn.close()
        data["symbols"][symbol] = {"symbol":symbol, "id":symbol, "board":board, "observed":"2026-12-25",
            "status":"A", "sessions":{"3":{"2026-12-25":"2026-12-25"}, "5":{"2026-12-26":"2026-12-28"}},
            "no_quotes":{}, "limits":[]}
    path = tmp_path / (snap.digest(data)+".json")
    path.write_bytes(snap.encode(data))
    return market, path


def change_fixture(market, sql, symbol="SBER"):
    conn = sqlite3.connect(market / f"{symbol}.sqlite")
    conn.execute(sql)
    conn.commit()
    conn.close()


def snapshot(tmp_path, data, minute=0):
    moment = datetime(2026,12,27,10,minute)
    return snap.capture(tmp_path, data[0], reference=data[1], clock=lambda: moment)


def test_asof_late_price_fix_integrity_and_archive(tmp_path):
    data = build_fixture(tmp_path)
    first = snapshot(tmp_path, data)
    change_fixture(data[0], "UPDATE candles SET close=101 WHERE ts LIKE '2026-12-26%'")
    second = snapshot(tmp_path, data, 2)
    assert first != second
    assert view_at(tmp_path, "2026-12-27T10:01")["symbols"]["SBER"]["rows"][-1]["close"] == 100
    assert view_at(tmp_path, "2026-12-27T10:02")["symbols"]["SBER"]["rows"][-1]["close"] == 101
    assert materialize(first)["symbols"]["SBER"]["rows"][-1]["close"] == 100
    with pytest.raises(LookupError):
        view_at(tmp_path, "2026-12-26T23:59")
    historical = view_at(tmp_path, "2026-12-26T23:59", reconstruct=True)
    assert historical["reconstruction"] and historical["symbols"]["SBER"]["rows"][-1]["date"] == "2026-12-25"
    assert assess(historical, "SBER")["status"] == "observe"
    with pytest.raises(LookupError):
        materialize(second, at="2026-12-27T10:01")
    (first / "events.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        snap.verify(first)


def test_real_weekend_rule_open_bar_zero_volume_and_dependent_filter(tmp_path):
    data = build_fixture(tmp_path)
    change_fixture(data[0], "UPDATE candles SET high=80 WHERE ts LIKE '2026-12-26%'", "IMOEX2")
    book = materialize(snapshot(tmp_path, data))
    bar = book["symbols"]["IMOEX2"]["rows"][-1]
    assert bar["volume"] == 0 and bar["value"] == 1050
    assert bar["weekend"] and bar["sessions"] == ["5"] and bar["trade_day"] == "2026-12-28"
    assert bar["date"] == "2026-12-26" and bar["closed_at"] == "2026-12-27T00:00:00"
    assert assess(book, "GAZP", index=False)["status"] == "usable"
    assert assess(book, "GAZP", index=True)["status"] == "observe"
    assert assess(book, "GAZP", adjusted=True)["status"] == "observe"
    assert assess(book, "GAZP", terms=True)["status"] == "observe"
    assert assess(book, "GAZP", since="2099-12-31")["status"] == "observe"
    with pytest.raises(ValueError):
        assess(book, "IMOEX")


def test_short_window_cannot_hide_index_problem_or_stale_quote(tmp_path):
    data = build_fixture(tmp_path)
    change_fixture(data[0], "UPDATE candles SET low=110 WHERE ts LIKE '2026-12-25%'", "IMOEX2")
    folder = snapshot(tmp_path, data)
    book = materialize(folder)
    assert assess(book, "SBER", since="2026-12-26")["status"] == "usable"
    assert "IMOEX2 · нарушение OHLC" in assess(book, "SBER", since="2026-12-26", index=True)["reasons"]
    late = materialize(folder, at="2026-12-29T13:00")
    assert any("свежесть" in reason for reason in assess(late, "SBER")["reasons"])
    early = materialize(folder, at="2006-01-23T13:00", reconstruct=True)
    assert not early["symbols"]["IMOEX2"]["rows"] and assess(early, "SBER")["status"] == "observe"


def test_missing_day_and_duplicate_are_never_filled(tmp_path):
    data = build_fixture(tmp_path)
    change_fixture(data[0], "DELETE FROM candles WHERE ts LIKE '2026-12-26%'")
    change_fixture(data[0], "INSERT INTO candles SELECT * FROM candles WHERE ts LIKE '2026-12-25%'", "GAZP")
    book = materialize(snapshot(tmp_path, data))
    assert book["symbols"]["SBER"]["counts"]["missing"] == 1
    assert len(book["symbols"]["SBER"]["rows"]) == 1
    assert book["symbols"]["GAZP"]["counts"]["duplicates"] == 1
    assert assess(book, "SBER")["status"] == assess(book, "GAZP")["status"] == "observe"
    conn = snap.readonly(data[0] / "GAZP.sqlite")
    fields = inventory(conn,"GAZP","2026-12-27T10:00")["frames"]["D"]
    conn.close()
    assert fields["duplicates"] == fields["open_rows"] == 1


@pytest.mark.parametrize("other", ["IMOEX", "IMOEXF", "SBER"])
def test_index_cannot_be_replaced(tmp_path, other):
    data = build_fixture(tmp_path)
    change_fixture(data[0], f"UPDATE meta SET value='{other}' WHERE key='ticker'", "IMOEX2")
    with pytest.raises(ValueError):
        snapshot(tmp_path, data)


def test_iss_cursor_session_date_and_empty_quotes():
    args = []
    def download(url, **params):
        i = params["start"]
        args.append(i)
        return {"history":{"columns":["BOARDID","SECID","TRADEDATE","TRADE_SESSION_DATE","TRADINGSESSION","CLOSE"],
                           "data":[["TQBR","SBER",f"2026-12-2{6+i}","2026-12-28","5", None if i else 110.]]},
                "history.cursor":{"columns":["INDEX","TOTAL"],"data":[[i,2]]}}
    mapping, missing = history(download,"SBER","test",5,"2026-12-27")
    assert mapping["2026-12-26"] == "2026-12-28" and missing == ["2026-12-27"]
    assert args == [0,1]
    with pytest.raises(ValueError):
        history(download,"GAZP","test",5,"2026-12-27")
    with pytest.raises(ValueError):
        history(download,"SBER","test",3,"2026-12-27")


def test_local_api_respects_archive_time_and_scope(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.routers import m1

    monkeypatch.setenv("INVESTOR_M1_HOME", str(tmp_path))
    monkeypatch.setattr(m1, "now", lambda: datetime(2026, 12, 27, 18))
    app = FastAPI()
    app.include_router(m1.router)
    client = TestClient(app)
    assert client.get("/m1").status_code == 404
    (tmp_path / "latest").write_text("../wrong")
    assert client.get("/m1").status_code == 503
    folder = snapshot(tmp_path, build_fixture(tmp_path))
    url = "/api/m1/SBER?at="
    assert client.get(url + "2026-12-28T12:00").status_code == 422
    assert client.get(url + "2026-12-25").status_code == 422
    assert client.get(url.replace("SBER", "IMOEXF") + "2026-12-26T23:59").status_code == 404
    assert client.get(url + "2026-12-26T23:59").status_code == 409
    value = client.get(url + "2026-12-26T23:59&reconstruct=true").json()
    assert value["reconstruction"] and value["last"]["date"] == "2026-12-25"
    value = client.get(url + "2026-12-27T10:00").json()
    assert value["snapshot"] == folder.name and value["last"]["date"] == "2026-12-26"
    (folder / "calendar.json").write_bytes(b"{}")
    assert client.get(url + "2026-12-27T10:00").status_code == 503


def test_saved_table_cannot_be_rewritten_or_open_as_formula(tmp_path):
    import csv
    from research.m1 import table

    path = tmp_path / "sample.csv"
    rows = [{"source": " =1+1", "pct": -0.5}]
    table(path, rows)
    table(path, rows)
    with pytest.raises(ValueError):
        table(path, [{"other": 1}])
    with path.open(encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream)) == [{"source": "' =1+1", "pct": "-0.5"}]
