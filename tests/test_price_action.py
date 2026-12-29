"""PA-1. Все свечи и карты в тестах искусственные, журнал изолирован."""
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
import sqlite3
import zlib

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from analysis.wavebook import ledger
from market_data.snapshots import digest, encode
from research import price_action as lab
from trend_models import price_action as pa
from web.routers import price_action as api

BASE = (100, 102, 98, 101)
TOP = (102, 107, 101, 105)
DOWN = (104, 105, 99, 100)
SAMPLE = [BASE]*15+[TOP, DOWN]


def series(rows):
    return pa.candles([(f"2023-{i+1:03}", *r) for i, r in enumerate(rows)])


def mirror(rows):
    return [(210-o, 210-l, 210-h, 210-c) for o,h,l,c in rows]


def marks(rows):
    return {x.code:x for x in pa.patterns(series(rows), len(rows)-1)}


@pytest.mark.parametrize("code, rows, expected", [
    ("pin", [(99,103,97,100),(102,112,100,101),(103,105,97,99)], -1),
    ("ppr", SAMPLE, -1),
    ("outside", [BASE,(101,104,97,100)], -1),
    ("cover", [BASE,(101,102,98,99)], -1),
    ("force", [(99,102,98,102)], 1),
    ("cppr", [(100,105,95,102), BASE, BASE, (103,108,97,106)], 1),
    ("rails", [BASE]*14+[(100,110,99,109),(109,110,99,100)], -1),
    ("inside", [(99,105,97,102), BASE], 0),
    ("double", [(99,107,93,99),(99,105,97,102),BASE], 0),
    ("archer", SAMPLE+[(102,103,100,101)], 0),
])
def test_patterns_are_symmetric(code, rows, expected):
    assert marks(rows)[code].side == expected
    assert marks(mirror(rows))[code].side == -expected


def test_strict_edges_doji_and_optional_right_eye():
    assert "inside" not in marks([(99,102,97,100), BASE])
    assert "outside" not in marks([BASE, (100,102,97,101)])
    assert "cover" not in marks([BASE, (101,101,99,100)])
    assert "ppr" not in marks(SAMPLE[:-1]+[(104,107,98,101)])
    assert "pin" not in marks([(99,103,97,100),(102,112,100,101),(103,113,97,99)])
    soft = marks([(99,103,97,100),(102,112,100,101),(103,109,97,99)])["pin"]
    assert soft.soft and pa.titles([soft])[0].endswith("*")
    assert marks([BASE,(101,103,97,101)])["outside"].side == 0
    assert not marks([BASE,(100,100,100,100)])
    assert "rails" not in marks([BASE]*14+[(100,110,99,109),(109,112,99,100)])
    assert "cppr" not in marks([(100,105,95,102), BASE, (103,108,97,106)])
    assert "cppr" not in marks([(100,105,95,102), BASE, BASE, (103,108,97,105)])


@pytest.mark.parametrize("rows", [
    [("1",100,99,98,100)], [("1",0,101,0,100)], [("1",100,101,98,"NaN")],
    [("1", *BASE),("1", *BASE)], [("2", *BASE),("1", *BASE)]])
def test_damaged_input_is_not_silently_shortened(rows):
    with pytest.raises(ValueError):
        pa.candles(rows)


def test_alert_known_on_third_close_and_cannot_repaint():
    assert pa.features(series(SAMPLE[:-1]), 16) is None
    alert = pa.features(series(SAMPLE), 16)
    assert (alert["side"],alert["simple"],alert["pa"],alert["atr"]) == (-1, True, True, 4)
    assert alert["support"] == ["ppr"]
    for future in ([BASE]*21, [(100,200,10,11)]*21):
        all_bars = series(SAMPLE + future)
        assert pa.features(all_bars, 16) == alert
        frozen = [pa.patterns(all_bars,i) for i in range(len(all_bars))]
        assert pa.features(all_bars, 16, frozen) == alert
        assert frozen[:17] == [pa.patterns(all_bars[:i+1], i) for i in range(17)]
    assert pa.features(series(mirror(SAMPLE)), 16)["side"] == 1
    assert pa.features(series(SAMPLE[:-1]+[(104,107,99,100)]), 16) is None
    assert pa.features(series([BASE]*15+[(99,107,97,104), DOWN]), 16) is None
    assert pa.features(series([BASE]*24), 16) is None


def test_opposing_figures_cancel_one_vote():
    data = [(100,102,94,101)]*14+[BASE, (100,107,97,106), (104,105,94,96)]
    alert = pa.features(series(data),16)
    assert "ppr" in alert["support"] and "outside" in alert["oppose"] and not alert["pa"]


@pytest.mark.parametrize("extra,result", [
    ([(100,107,96,99)], "target_first"), ([(100,108,98,100)], "invalidated"),
    ([(100,108,96,99)], "ambiguous"), ([BASE], "expired"),
])
def test_full_window_only_and_touch_vs_strict(extra, result):
    for reflect in (lambda x:x, mirror):
        rows = series(reflect(SAMPLE + extra + [BASE]*19))
        signal = pa.features(rows,16)
        assert lab.outcome(rows,16,signal)[0] == result
        assert lab.outcome(rows[:-1],16,signal) == ("pending", None)
    rows = series(SAMPLE+[(100,104,99,102)]+[BASE]*19)
    assert lab.outcome(rows,16,pa.features(rows,16),symmetric=True)[0] == "invalidated"


def test_nonoverlap_keeps_first_even_when_next_would_win():
    rows = series(SAMPLE + [BASE]*10 + [TOP, DOWN] + [BASE]*10 + [TOP, DOWN] + [BASE]*20)
    obs, _ = lab.select("SBER", rows, {rows[35].time})
    assert [x["selected"] for x in obs] == [True, False, True]
    assert obs[0]["dividend"] and not obs[-1]["dividend"]
    assert all(x["fractal"] and x["pa"] for x in obs)
    assert lab.totals(obs, "result")["expired"] == 3


def test_fractal_and_event_are_separate():
    events, _ = lab.select("SBER", series(SAMPLE+[(100,109,98,101)]), set())
    assert events[0]["fractal"] is False and events[0]["pa"] and not events[0]["deadline"]
    events, _ = lab.select("SBER", series(SAMPLE), set())
    assert events[0]["fractal"] is None and events[0]["pa"]


def test_pairs_share_calendar_blocks_and_duplicate_waves_do_not_add_hits():
    rows = [dict(pa=flag,date=str(i),result="target_first" if flag else "expired", equal="expired")
            for i in range(120) for flag in (True,False)]
    assert lab.interval(rows, list(map(str,range(120)))) == [[100.,100.],[0.,0.]]
    row = dict(symbol="SBER", e="day",side=1,price=50,eligible=True,pa=True,lead=6,proven=False)
    assert lab.wave_summary([row,row])["alerts"] == 1
    with pytest.raises(ValueError):
        lab.wave_summary([row,dict(row,pa=False)])


def layer():
    raw = [[bar.time,*(float(v) for v in (bar.open,bar.high,bar.low,bar.close))]
           for bar in series(SAMPLE+[(99,101,97,98)])]
    point = dict(time=raw[11][0],confirmedBar=raw[14][0],price=98,kind="LOW",index=21)
    return dict(left=10, bars=len(raw)+10, candles=raw, last=raw[-1][0], tf="D", bad=False,
                models=[dict(id="first", points=[point])], alternatives=[], slice="abc")


def test_layer_uses_recorded_offset_and_fails_closed():
    view = layer()
    before = deepcopy(view)
    current = api.inspect(view)
    assert view == before and current["recent"][0]["index"] == 26
    assert "reason" in current["anchors"]["first"]
    assert "reason" in current["legs"]["first"]  # low already broken
    assert "reason" in api.inspect(dict(view, bad=True))
    with pytest.raises(ValueError):
        api.inspect(dict(view, left=0))
    view["models"][0]["points"][0]["price"] = 500
    with pytest.raises(ValueError):
        api.inspect(view)


def test_leg_does_not_treat_late_anchor_as_known():
    view = layer()
    view["candles"][11][3] = 90
    point = view["models"][0]["points"][0]
    point.update(price=90, confirmedBar=view["last"])
    leg = api.inspect(view)["legs"]["first"]
    assert leg["state"]["pa"] and not leg["known"] and leg["extreme"] == 107
    view["candles"][-1][2] = 107
    assert "reason" in api.inspect(view)["legs"]["first"]


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


def test_archive_read_is_bound_to_issue_symbol_and_frame(tmp_path,monkeypatch,client):
    file = tmp_path/"test.sqlite"
    monkeypatch.setenv("INVESTOR_WAVEBOOK_PATH",str(file))
    case = dict(symbol="SBER",mode="replay",asOf="2023-02-10",captured="later",revision="r",
                fingerprint="a"*64,layers={"D":layer()})
    conn = ledger.connect(file)
    conn.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?)",
                 (1,"SBER","replay",case["asOf"],"later","r","a"*64,digest(case),zlib.compress(encode(case))))
    conn.close()
    original = file.read_bytes()
    def get(symbol="SBER", tf="D", key="a"*64):
        return client.get(f"/price-action/waves/{symbol}/1/{tf}", params={"fingerprint":key})
    assert get().json()["recent"][0]["side"] == -1
    assert get("GAZP").status_code == 404
    assert get(tf="X").status_code == 404
    assert get(key="b"*64).status_code == 409
    assert get(key="wrong").status_code == 422
    assert file.read_bytes() == original
    with sqlite3.connect(file) as conn:
        conn.execute("UPDATE observations SET checksum='wrong'")
    assert get().status_code == 503


def test_report_requires_original_publication_and_hash(tmp_path, monkeypatch, client):
    monkeypatch.setattr(api,"HOME",tmp_path)
    assert client.get("/price-action").status_code == 404
    assert client.get("/price-action/files/other.csv").status_code == 404
    report = dict(version=pa.VERSION, through=lab.THROUGH, admission=False, source=lab.SOURCE,
                  protocol=lab.PROTOCOL, results=dict.fromkeys(lab.NAMES),
                  files=dict.fromkeys(lab.FILES,sha256(b"rows").hexdigest()))
    key = digest(report)
    folder = tmp_path/key
    folder.mkdir()
    (tmp_path/"published").write_text(key)
    path = folder/"report.json"
    path.write_text(json.dumps(report))
    csv = folder/"waves.csv"
    csv.write_bytes(b"rows")
    assert client.get("/price-action/files/waves.csv").content == b"rows"
    csv.write_bytes(b"tampered")
    assert client.get("/price-action/files/waves.csv").status_code == 503
    path.write_text("{}")
    assert client.get("/price-action").status_code == 503


def test_delayed_check_ignores_target_hit_before_fractal():
    from research.price_action_check import after_fractal
    bars = series(SAMPLE + [(100,103,96,99)] + [BASE]*20)
    sample, _ = lab.select("SBER", bars, set())
    assert sample[0]["fractal"] and sample[0]["result"] == "target_first"
    report = {"start":"2023", "results":{"SBER":[[b.time,b.open,b.high,b.low,b.close] for b in bars]}}
    check = after_fractal(report, sample)
    assert check["groups"][0]["yes"]["expired"] == 1
    assert check["interval"] == [None,None]
    sample[0]["checked"] = "wrong"
    with pytest.raises(ValueError):
        after_fractal(report, sample)


def test_early_check_exposes_both_outcomes_without_double_counting():
    from research.price_action_check import breakdown
    cases, raw = [], {}
    for symbol, third in (("SBER", DOWN), ("GAZP", (103,105,102,104))):
        bars = series(SAMPLE[:-1]+[third]+[BASE]*22)
        sample, _ = lab.select(symbol, bars,set())
        cases.extend(sample)
        raw[symbol] = [[b.time,b.open,b.high,b.low,b.close] for b in bars]
    stats = lab.summarize(cases,[b.time for b in bars])
    assert not stats["passed"] and stats["primary"] == 2
    assert stats["groups"][0]["yes"]["n"] == stats["groups"][0]["no"]["n"] == 1
    extra = breakdown({"observations":cases, "start":"2023", "results":raw})
    assert extra["groups"][0]["regular"]["yes"]["n"] == 1
    assert extra["groups"][1]["equal"]["no"]["n"] == 1
