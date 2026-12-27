"""Проверка семи интервалов и журнала. Все записи тестов создаются во временных базах."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from time import sleep

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from analysis.data_fingerprint import data_slice_id
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from analysis.wavebook import ledger, logic, probe
from research import wave_validation as stats
from web import wave_book as service
from web.routers import wavebook as api


def candles(n=16):
    return pd.DataFrame({"open": 100., "high": 102., "low": 98., "close": 101., "volume": 5.},
                        index=pd.date_range("2023-07-01", periods=n))


def hypothesis(frame):
    pts = [{"idx": i, "timestamp": str(frame.index[i]), "kind": k, "price": v, "confirmed_idx": i+2}
           for i, k, v in ((0, "LOW", 98.), (4, "HIGH", 102.), (8, "LOW", 98.))]
    return WaveCount("SBER", "D", "minor", "impulse", "developing", "UP",
                     current_wave="3", points=pts, invalidation_price=98., invalidation_rule="w3_breaks_w2_end",
                     targets=[{"kind": "level", "id": "first", "price": 106.}],
                     rule_results=[{"rule": "parent_role", "result": "UNKNOWN"}],
                     checklist_items=[{"label": "Строение", "result": "UNKNOWN"}], checklist_verdict="open")


def snapshot(frame, day, *, live=False, target=106., revision=service.REVISION):
    m = hypothesis(frame)
    m.targets[0]["price"] = target
    ls, frames = {}, {}
    for tf in logic.FRAMES:
        daily = tf == "D"
        ls[tf] = {"tf": tf, "bars": len(frame) if daily else 0, "models": [logic.describe(m, frame)] if daily else [],
                  "alternatives": [], "paths": logic.paths([m], frame)[0] if daily else [],
                  "slice": data_slice_id(frame) if daily else "", "closed": str(logic.closes(frame, -1, tf))}
        frames[tf] = frame if daily else None
    book = {"symbol": "SBER", "mode": "map" if live else "replay", "asOf": day, "day": None if live else day,
            "revision": revision, "layers": ls}
    book["fingerprint"] = logic.digest(book)
    return book, frames


def test_evidence_and_hard_limits():
    frame = candles()
    m = hypothesis(frame)
    assert logic.eligible(m) and not logic.proven(m)
    good = replace(m, structure_confirmed=True, checklist_verdict="pass",
                   checklist_items=[{"result": "PASS"}], rule_results=[{"result": "PASS", "rule": "a"}])
    assert logic.proven(good)
    for changes in ({"overlap_exception": True}, {"checklist_verdict": "fail"}, {"rule_results": [{"result": "FAIL"}]},
                    {"pattern": "unknown"}, {"status": "invalid"}, {"points": []}):
        broken = replace(good, **changes)
        assert not logic.eligible(broken) and not logic.proven(broken)
        assert logic.paths([broken], frame) == ([], [])
    card = logic.describe(m, frame)
    assert card["points"][0]["delayBars"] == 2
    assert card["points"][0]["available"] == "2023-07-04 00:00:00"
    assert card["id"] == logic.identity(replace(m, score=7, role="alternative"))
    assert card["id"] != logic.identity(replace(m, timeframe="4H"))


def test_conditional_paths_are_distinct_and_right_sided():
    frame = candles()
    m = hypothesis(frame)
    alias = replace(m, pattern="leading_diagonal")
    solution, rejected = logic.paths([m, alias, replace(m, status="complete"),
                                      replace(m, current_wave_status="complete"), replace(m, invalidation_price=110.),
                                      replace(m, invalidation_rule=None), replace(m, targets=[]),
                                      replace(m, pattern="zigzag")], frame)
    assert len(solution) == 1 and len(set(solution[0]["models"])) == 2 and not solution[0]["proven"]
    assert [x["cause"] for x in rejected] == ["completed_structure", "completed_structure", "missing_level",
                                               "missing_level", "no_target", "complex_rules"]
    frame.iloc[3, 1] = 107.
    assert logic.paths([m], frame)[1][0]["cause"] == "already_reached"


@pytest.mark.parametrize("wave,op,hi,lo,expected", [
    ("3", 100., 104., 98., "pending"), ("4", 100., 104., 98., "invalidated"),
    ("3", 100., 106., 97., "ambiguous"), ("3", 106., 107., 97., "target_first"),
    ("3", 97., 107., 97., "invalidated"), ("3", 100., 106., 98., "target_first")])
def test_boundaries_and_order(wave, op, hi, lo, expected):
    frame = candles(17)
    path = logic.paths([replace(hypothesis(frame), current_wave=wave)], frame.iloc[:-1])[0][0]
    frame.iloc[-1, :3] = [op, hi, lo]
    assert logic.outcome(frame, path)[0] == expected
    assert logic.outcome(frame.iloc[:-1], path) == ("pending", None)
    assert logic.outcome(frame.iloc[:-2], path) == ("unknown", None)


def turn(i, price=100., kind="LOW"):
    return {"kind": kind, "price": price, "time": str(i), "start": str(i), "end": str(i+1)}


def pair():
    a, b = turn(1), turn(4, 120., "HIGH")
    parent = {"id": "p", "points": [a, b], "wave": "1", "pattern": "impulse", "complete": True}
    child = {"id": "c", "points": [a, b], "name": "младшая", "pattern": "impulse", "direction": "UP",
             "complete": True, "proven": True}
    return parent, child


def test_degree_role_and_evidence_are_separate():
    p, c = pair()
    assert logic.compare(p, c)["result"] == "compatible"
    assert logic.compare(p, dict(c, direction="DOWN"))["result"] == "degree"
    assert logic.compare(p, dict(c, points=[turn(2), c["points"][-1]]))["result"] == "degree"
    assert logic.compare(p, dict(c, pattern="zigzag"))["result"] == "rule"
    assert logic.compare(p, dict(c, proven=False))["result"] == "insufficient"
    assert logic.compare(p, dict(c, proven=False, pattern="zigzag"))["result"] != "rule"
    assert logic.compare(dict(p, complete=False, points=p["points"][:1]), c)["result"] == "partial"
    assert not logic.same_turn(turn(2), turn(2, 101.))
    assert not logic.same_turn(turn(2), turn(3))
    assert not logic.same_turn(turn(2), turn(2, kind="HIGH"))
    assert not logic.fits_role(dict(p, wave="2"), dict(c, pattern="triangle"))
    assert logic.fits_role(dict(p, wave="4"), dict(c, pattern="triangle"))
    assert not logic.fits_role(dict(p, wave="3"), dict(c, pattern="ending_diagonal"))


def test_ladder_does_not_skip_missing_frame_or_hide_alternative():
    p, c = pair()
    layers = {tf: {"bad": False, "models": [], "alternatives": []} for tf in logic.FRAMES}
    layers["M"]["models"] = [p]
    layers["W"]["models"] = [dict(c, id="other", direction="DOWN", wave="1"), dict(c, wave="1")]
    links = logic.ladder(layers)
    assert len(links) == 6 and links[0]["status"] == "alternative"
    assert links[0]["legs"][0]["matches"][1]["child"] == "c"
    assert all(e["status"] == "insufficient" for e in links[1:])
    layers["M"]["bad"] = True
    assert logic.ladder(layers)[0]["status"] == "insufficient"


def test_pivot_probe_rejects_duplicate_anchors_and_ambiguous_size():
    p, _ = pair()
    a, b = p["points"]
    points = [(SwingPoint(i, x["time"], x["price"], x["kind"], i+1), x) for i, x in enumerate((a, b))]
    assert probe.inspect_leg(p, "1", a, b, (points, None))["status"] == "UNKNOWN"
    assert probe.inspect_leg(p, "1", a, b, (points*2, None))["reason"] == "anchors"
    assert probe.check_leg(p, "1", [points[0][0]]*4, None) == "UNKNOWN"


def test_probe_goes_deeper_only_when_needed(monkeypatch):
    p, _ = pair()
    layers = {tf: {"models": [p], "bad": False} for tf in logic.FRAMES}
    edges = [{"upper": "D", "lower": "8H", "legs": [{"wave": "1"}]}]
    monkeypatch.setattr(probe, "pivots", lambda frame, tf, window: tf)
    monkeypatch.setattr(probe, "inspect_leg", lambda p, w, a, b, tf: {"status": "PASS" if tf == "4H" else "UNKNOWN"})
    probe.inspect_structure(edges, layers, dict.fromkeys(logic.FRAMES, 1))
    assert {x["tf"] for x in edges[0]["legs"][0]["probes"]} == {"8H", "4H"}


def test_closed_short_group_and_future_denied():
    frame = candles().iloc[:2].copy()
    frame["confirmed_at"] = frame.index + pd.Timedelta(hours=2)
    cutoff = frame.confirmed_at.iloc[-1]
    service.checked_history(frame, "8H", cutoff)
    with pytest.raises(ValueError):
        service.checked_history(frame, "8H", cutoff - pd.Timedelta(seconds=1))
    frame.iloc[0, -1] = cutoff + pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):
        service.checked_history(frame, "8H", cutoff)
    with pytest.raises(ValueError):
        service.checked_history(candles().iloc[::-1], "D", cutoff)


def test_ledger_freezes_issue_and_records_first_sighting(tmp_path):
    path = tmp_path / "book.sqlite"
    frame = candles(18)
    book, frames = snapshot(frame.iloc[:16], "2023-07-16")
    first = ledger.record(path, book, frames)
    assert ledger.record(path, book, frames) == first
    second = ledger.record(path, *snapshot(frame.iloc[:17], "2023-07-17", target=110.))
    assert second["previous"] == first["seq"]
    layer = second["layers"]["D"]
    assert layer["change"]["streak"] == 2
    assert layer["episodes"][0]["target"] == 106. and len(layer["episodes"]) == 1
    assert layer["models"][0]["points"][0]["firstSeen"] == "2023-07-16"
    assert layer["episodes"][0]["observations"] == 2
    frame.iloc[-1, 1] = 108.
    third = ledger.record(path, *snapshot(frame, "2023-07-18", target=110.))
    episode = third["layers"]["D"]["episodes"][0]
    assert episode["state"] == "target_first" and episode["ended"] == "2023-07-19 00:00:00"
    assert ledger.get(path, "SBER", first["seq"]) == first
    assert ledger.record(path, book, frames) == first
    assert len(ledger.entries(path, "SBER")) == 3
    with pytest.raises(KeyError):
        ledger.get(path, "GAZP", first["seq"])


def test_modes_intraday_and_revisions_are_independent(tmp_path):
    path = tmp_path / "book.sqlite"
    frame = candles()
    end = ledger.record(path, *snapshot(frame, "2023-07-16"))
    earlier = ledger.record(path, *snapshot(frame.iloc[:-1], "2023-07-16T12:00:00"))
    assert earlier["previous"] is None
    assert ledger.record(path, *snapshot(frame, "2023-07-16")) == end
    later = ledger.record(path, *snapshot(frame, "2023-07-17"))
    assert later["previous"] == end["seq"]
    live = ledger.record(path, *snapshot(frame, "2023-07-16", live=True))
    assert live["previous"] is None
    assert live["layers"]["D"]["episodes"][0]["firstSeen"] == live["captured"]
    version = ledger.record(path, *snapshot(frame, "2023-07-17", revision="new"))
    assert version["previous"] is None
    frame.iloc[2, 0] = 101.
    corrected = ledger.record(path, *snapshot(frame, "2023-07-18"))
    assert corrected["layers"]["D"]["change"]["kind"] == "revision"
    assert corrected["layers"]["D"]["episodes"][0]["observations"] == 1


def test_live_does_not_claim_unknown_pre_capture_move(tmp_path, monkeypatch):
    path = tmp_path / "book.sqlite"
    frame = candles(17)
    monkeypatch.setattr(ledger, "moscow_now", lambda: pd.Timestamp("2023-07-17 13:15"))
    ledger.record(path, *snapshot(frame.iloc[:16], "2023-07-16", live=True))
    frame.iloc[-1, 1] = 109.
    monkeypatch.setattr(ledger, "moscow_now", lambda: pd.Timestamp("2023-07-18 08:15"))
    saved = ledger.record(path, *snapshot(frame, "2023-07-17", live=True))
    item = saved["layers"]["D"]["episodes"][0]
    assert not item["visible"] and item["state"] == "ambiguous"


def test_no_record_of_damaged_or_foreign_data(tmp_path):
    path = tmp_path / "book.sqlite"
    book, frames = snapshot(candles(), "2023-07-16")
    with pytest.raises(ValueError):
        ledger.record(path, {**book, "symbol": "GAZP"}, frames)
    with pytest.raises(ValueError):
        ledger.record(path, book, {**frames, "D": candles(17)})
    saved = ledger.record(path, book, frames)
    with closing(ledger.connect(path)) as conn:
        conn.execute("UPDATE observations SET body=?", (b"damaged",))
    with pytest.raises(ValueError):
        ledger.get(path, "SBER", saved["seq"])


def test_archive_routes_busy_retry_and_symbol_filter(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    monkeypatch.setenv("INVESTOR_WAVEBOOK_PATH", str(tmp_path / "book.sqlite"))
    monkeypatch.setattr(api, "source_token", lambda _: "source")
    requests = []
    def collect(symbol, day, progress):
        requests.append((symbol, day))
        progress("D", 1)
        return snapshot(candles(), day)
    monkeypatch.setattr(api, "collect", collect)
    assert client.get("/waves/SBER").status_code == 200
    assert client.get("/waves/LKOH").status_code == 404
    assert client.post("/api/waves/LKOH").status_code == 404
    assert client.get("/api/waves/LKOH/archive").status_code == 404
    for day in ["2023-07", "2023-02-29", "2099-02-28", "2023-07-16T25:10"]:
        assert client.post("/api/waves/SBER", params={"as_of": day}).status_code in (400, 422)
    assert not requests
    url = "/api/waves/SBER?as_of=2023-07-16"
    for _ in range(60):
        r = client.post(url)
        if r.status_code != 202:
            break
        assert r.json()["total"] == 7
        sleep(.02)
    assert r.status_code == 200 and r.json()["mode"] == "replay"
    assert client.post(url).json() == r.json()
    assert len(requests) == 1 and len(client.get("/api/waves/SBER/archive").json()) == 1
    assert client.get("/api/waves/GAZP/archive?seq=1").status_code == 404
    assert client.get("/api/waves/SBER/archive?seq=1").json() == r.json()
    assert client.get("/api/waves/SBER/archive?seq=0").status_code == 422
    assert client.get("/api/waves/SBER/archive?seq=9223372036854775808").status_code == 422


def event(i, outcome="target_first", **kwargs):
    day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=i)
    return {"index": i, "end": i+20, "event": str(i), "models": ["m"+str(i)], "group": ["g"], "state": outcome,
            "day": str(day.date()), "until": str((day+pd.Timedelta(days=20)).date()),
            "quality": True, "proven": True, "symbol": "SBER", **kwargs}


def test_validation_uses_only_previous_disjoint_windows():
    rows = [event(0), event(10), event(20, "invalidated"), event(21)]
    assert stats.disjoint(rows) == [rows[0], rows[2]]
    result = stats.evaluate(rows, "2025")
    assert result["n"] == 1 and result["baseBrier"] == result["brier"] == 1
    assert result["calibration"][0]["difference"] == 1 and result["wilson"]
    assert stats.evaluate(rows, "2024")["brier"] is None
    with pytest.raises(ValueError):
        stats.evaluate(rows + [event(60, symbol="GAZP")], "2025")


def test_validation_deduplicates_aliases_and_never_unlocks_percent():
    rows = [event(0, proven=False), event(21, models=["m0"]), event(42, event="21"),
            event(63, quality=False), event(84, until=None)]
    cases = [dict(symbol="SBER", source="abc", day=row["day"], events=[row],
                  pathCount=1, excluded=[]) for row in rows]
    res = stats.summary(cases)
    assert res["dependent"] == 2 and res["confirmedEligible"] == 0
    assert not res["publication"] and res["status"] == "insufficient_data"
    assert res["checks"]["2025"]["wilson"] is None
    foreign = deepcopy(cases)
    foreign[-1]["source"] = "different"
    with pytest.raises(ValueError):
        stats.summary(foreign)
