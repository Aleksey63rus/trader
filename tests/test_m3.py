"""М3. Формулы, границы доступности и фиксация одной общей карточки."""
from copy import deepcopy
from datetime import date, datetime, timedelta
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from market_data.snapshots import SYMBOLS, digest, encode
from market_sessions.calendar import DEFAULT_EVIDENCE, load_evidence, session_for
from scenario_journal import ledger
from scenario_journal.workflow import Conflict
from tests.test_m1 import build_fixture, snapshot
from trend_models.examples import CASES, checks, fixture
from trend_models.rules import MODELS, boundary, timeline
from trend_models.service import overview, record
from web.app import app
from web.routers import trends
from web.routers.journal import path_for


def codes(row):
    return [row["models"][k]["state"] for k in MODELS]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_manual_answers_and_numbers(case):
    result = checks()[case]
    assert result["actual"] == result["expected"]
    assert result["values"] == result["numbers"]
    assert result["ok"]


def test_neutral_warmups_are_not_negative_answers():
    result = timeline(*fixture([]))
    for key, n in (("momentum",127), ("average",200), ("channel",21)):
        assert all(x["models"][key]["state"] == "unknown" for x in result[:n-1])
        assert result[n-1]["models"][key]["state"] == "flat"
    assert result[198]["group"]["status"] == "incomplete"
    assert result[199]["group"]["status"] == "inactive"


def test_single_trend_group_holding_does_not_renew_entry():
    rows = timeline(*fixture([110,111,112]))
    assert codes(rows[-3]) == ["enter"] * 3
    assert rows[-3]["group"]["entries"] == 3 and rows[-3]["group"]["groups"] == 1
    assert codes(rows[-1]) == ["hold"] * 3 and rows[-1]["group"]["entries"] == 0
    for m in rows[-1]["models"].values():
        assert m["since"] == rows[-3]["day"]
        assert m["entry_expires"] == rows[-3]["valid_until"] < rows[-1]["valid_until"]


def test_extreme_is_not_breakout_and_channel_uses_prior_bars():
    bars, _ = fixture([100, 110, 140])
    bars[-3]["high"] = 135
    first, second, third = timeline(bars)[-3:]
    assert first["models"]["channel"]["state"] == "flat"
    assert second["models"]["channel"]["state"] == "flat"
    assert third["models"]["channel"]["state"] == "enter"
    assert third["models"]["channel"]["features"] == {"high20":135.0, "low10":99.0}


def test_equality_and_reentry():
    r = timeline(*fixture([110,100,90,120]))
    assert codes(r[-3]) == ["exit","hold","hold"]
    assert codes(r[-2]) == ["flat","exit","exit"]
    assert codes(r[-1]) == ["enter","enter","enter"]
    assert all(m["since"] == r[-1]["day"] for m in r[-1]["models"].values())


@pytest.mark.parametrize("change", [{"gap_before":True},{"source":"built from 1H"},{"valid":False},
                                    {"high":90},{"close":float("inf")},{"sessions":[]},{"conflict":True}])
def test_invalid_or_discontinuous_series_restarts(change):
    bars, _ = fixture([110,120,121])
    bars[-2].update(change)
    result = timeline(bars)
    assert codes(result[-2]) == codes(result[-1]) == ["unknown"]*3
    assert result[-1]["group"]["groups"] == 0


def test_duplicate_missing_and_known_weekend():
    bars, gaps = fixture([None, 110]+[110]*20)
    r = timeline(bars, gaps)
    assert r[200]["close"] is None and codes(r[200]) == ["unknown"]*3
    assert codes(r[-1]) == ["unknown", "unknown", "flat"]
    assert codes(timeline([*bars, bars[-1]])[-1]) == ["unknown"]*3
    with pytest.raises(ValueError):
        timeline(bars[::-1])
    bars[-1]["trade_day"] = "2026-08-17"
    bars[-1]["sessions"] = ["5"]
    assert timeline(bars)[-1]["trade_day"] == "2026-08-17"


def test_append_and_corrupt_future_leave_prefix_and_input_unchanged():
    source, _ = fixture([110,111,80,101])
    original = deepcopy(source)
    day = source[-3]["date"]
    previous = timeline(source[:-2])
    assert timeline(source)[:-2] == previous and source == original
    source[-1]["low"] = 0
    source[-2]["close"] = 10000
    assert timeline(source, through=day) == previous == timeline(source)[:-2]


def fixed_clock():
    return datetime(2026,12,27,11,0)


@pytest.fixture
def market(tmp_path, monkeypatch):
    folder, ref = build_fixture(tmp_path)
    evidence = load_evidence(DEFAULT_EVIDENCE)
    reference = json.loads(ref.read_bytes())
    for symbol in SYMBOLS:
        index = symbol == "IMOEX2"
        dates = {}
        for offset in range(300):
            day = date(2026,12,26) - timedelta(days=offset)
            info = session_for(evidence,"index" if index else "stock",day)
            if info["status"] not in ("closed","conflict"):
                dates[day.isoformat()] = info.get("trading_date") or day.isoformat()
            if len(dates)==205:
                break
        sec = reference["symbols"][symbol]
        sec["sessions"] = {"3": dates}
        rows=[]
        for n,d in enumerate(sorted(dates)):
            cl = 100 if n < 204 else 110
            rows.append(("D",d+" 00:00:00",cl,cl+1,cl-1,cl,0 if index else 10,500,"ISS"))
        with sqlite3.connect(folder/(symbol+".sqlite")) as con:
            con.execute("DELETE FROM candles WHERE ts < '2026-12-27'")
            con.executemany("INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?)",rows)
            con.execute("UPDATE candles SET close=99999 WHERE ts LIKE '2026-12-27%'")
            if index:
                con.execute("UPDATE candles SET high=1 WHERE ts LIKE '2026-12-26%'")
        con.close()
    new_ref=tmp_path/(digest(reference)+".json")
    new_ref.write_bytes(encode(reference))
    source=snapshot(tmp_path,(folder,new_ref))
    summary={"snapshot":source.name}
    code=digest(summary)
    out=tmp_path/"reports"/code
    out.mkdir(parents=True)
    (out/"report.json").write_bytes(encode(summary))
    (tmp_path/"latest").write_text(code,encoding="ascii")
    monkeypatch.setenv("INVESTOR_M1_HOME",str(tmp_path))
    return tmp_path


def test_independent_of_bad_index_open_day_and_earlier_unknown(market):
    r=overview(market,clock=fixed_clock)
    assert set(r["stocks"])=={"SBER","GAZP"}
    assert r["index"]["reasons"]
    s=r["stocks"]["SBER"]
    assert s["rows"]==205 and s["can_record"] and s["selected"]["close"]==110
    assert s["selected"]["closed_at"]==boundary("2026-12-26")
    assert s["selected"]["valid_until"]=="2026-12-28T00:00:00"
    past=overview(market, day="2026-12-25",clock=fixed_clock)
    assert past["assumed"] and past["stocks"]["SBER"]["selected"]["close"]==100
    missing=overview(market,day="2026-01-01",clock=fixed_clock)
    assert missing["stocks"]["GAZP"]["selected"] is None
    late=overview(market,clock=lambda:datetime(2026,12,29))
    assert not late["stocks"]["SBER"]["can_record"]
    with pytest.raises(ValueError):
        overview(market,day="2026-12-27",clock=fixed_clock)


def test_m2_rejects_stale_panel_and_other_symbol(market):
    stock=overview(market,clock=fixed_clock)["stocks"]["SBER"]
    path=path_for("work")
    for symbol,proof in [("SBER","f"*64),("GAZP",stock["proof"])]:
        with pytest.raises(Conflict):
            record(path,market,symbol,None,proof,clock=fixed_clock)
    assert not path.exists()


@pytest.mark.parametrize("day", [None,"2026-12-25"])
def test_scan_and_m2_api_use_verified_rows(market,monkeypatch,day):
    monkeypatch.setattr(trends,"overview",lambda *a,**kw:overview(*a,**kw,clock=fixed_clock))
    monkeypatch.setattr(trends,"record",lambda *a,**kw:record(*a,**kw,clock=fixed_clock))
    api=TestClient(app)
    page=api.get("/scan").text
    assert "trends.js" in page and "loadOverview()" in page
    record_url="/api/m3/record"
    r=api.get("/api/m3",params={"day":day} if day else {}).json()
    s=r["stocks"]["SBER"]
    cmd={"day":day,"symbol":"SBER","proof":s["proof"]}
    assert not path_for("work").exists()
    assert api.post(record_url,json=cmd).status_code==403
    api.headers.update({"X-Investor-Journal":"m2"})
    assert api.post(record_url,json=dict(cmd,prices=[1,2,3])).status_code==422
    assert api.post(record_url,json=dict(cmd,symbol="IMOEX2")).status_code==422
    assert api.post(record_url,json=dict(cmd,proof="0"*64)).status_code==409
    result=api.post(record_url,json=cmd)
    assert result.status_code==200,result.text
    assert api.post(record_url,json=cmd).json()["duplicate"]
    entry,=ledger.history(path_for("work"),result.json()["stream"])["events"]
    assert entry["origin"]==("reconstruction" if day else "current")
    body=entry["body"]
    assert body["portfolio"] is None and len(body["signals"])==3
    assert body["data"]["series"]["SBER"]["sha256"]==s["sha256"]
    assert body["data"]["snapshot"]==r["snapshot"]
    assert ledger.audit(path_for("work"))["events"]==1


def test_unpublished_new_snapshot_cannot_replace_shown_m1(market):
    stock=overview(market,clock=fixed_clock)["stocks"]["SBER"]
    raw=market/"markets"
    ref=next(p for p in market.glob("*.json") if len(json.loads(p.read_bytes())["symbols"]["SBER"]["sessions"]["3"])>100)
    snapshot(market,(raw,ref),3)
    with pytest.raises(Conflict):
        record(path_for("work"),market,"SBER",None,stock["proof"],clock=fixed_clock)
    assert not path_for("work").exists()


def test_modified_m1_report_is_rejected(market):
    next((market/"reports").glob("*/report.json")).write_bytes(b"{}")
    with pytest.raises(ValueError):
        overview(market,clock=fixed_clock)
