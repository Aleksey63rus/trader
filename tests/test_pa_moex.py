"""Искусственные свечи, локальные временные файлы, без клиентских данных."""
from decimal import Decimal as D
from hashlib import sha256
from types import SimpleNamespace as Obj

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backtesting.pa_moex import Portfolio, relative, setup, window
from market_data.snapshots import digest, encode
from research import pa_hold, pa_moex as lab, pa_moex_publish as pub
from research.pa_hours import matches, roll
from trend_models.pa_levels import Trigger, crossing, read, zones
from trend_models.price_action import candles
from web.routers import pa_moex as api, price_action


def series(tail=()):
    rows = [(100,115-i//10,83+i//10,101) for i in range(120)]
    return candles([(f"{i:03}",*r) for i,r in enumerate(rows+list(tail))])


def test_clusters_use_known_pairs_once():
    a = series()
    b = series([(104,200,2,105),(100,170,36,99)])
    assert zones(b,120)==zones(a,120)
    assert not zones(b,119)
    assert zones(a,120)
    assert all(z["as_of"]=="119" and len(set(z["pairs"]))>=2 for z in zones(a,120))
    # Все три диапазона опираются на один последний бар.
    c = series([(103,200,30,103)])
    assert not zones(c,121)


def test_daily_cluster_is_causal_and_visible_on_the_map():
    a = series([(100,103,92,97),(97,103,94,102),(102,203,22,103)])
    x = read(a,121,set())
    assert x==read(a[:122],121,set()) and x["zone"]["as_of"]<x["e"]
    assert read(a,121,{"120"})["excluded"] and read(a,121,{"121"})["excluded"]
    assert not read(a,121,{"122"})["excluded"]
    rows = [(r.time,r.open,r.high,r.low,r.close) for r in a[:122]]
    view = price_action.inspect(dict(candles=rows,left=0,bars=len(rows),bad=False,
                                     last="121",models=[],alternatives=[]))
    assert view["latest"]["zone"]==x["zone"] and view["latest"]["has_history"]


@pytest.mark.parametrize("side",[1,-1])
def test_moving_levels_are_mirrored_and_fixed_control_is_unchanged(side):
    a = Trigger(side,"t",D(105 if side==1 else 90),D(90 if side==1 else 105))
    prior,today = series([(99,102,94,96),(96,101,92,99)])[-2:]
    assert a.advance(prior,today,False).prices(D(".1"))==a.prices(D(".1"))
    moved = a.advance(prior,today,True)
    assert moved.days==1 and a.days==0
    level,stop = moved.prices(D(".1"))
    assert (level,stop)==((D("102.1"),D("89.9")) if side==1 else (D("93.9"),D("105.1")))


@pytest.mark.parametrize("side,hi,lo,state",[
    (1,105,93,"hit"),(-1,103,90,"hit"),(1,103,90,"invalid"),(-1,105,93,"invalid"),
    (1,105,90,"ambiguous"),(-1,105,90,"ambiguous"),(1,104,91,"wait"),(-1,104,91,"wait")])
def test_crossing_only_from_main_morning(side,hi,lo,state):
    bars = [("09:00",98,120,77,500),("10:00",98,hi,lo,1000)]
    level,stop = (D(105),D(90)) if side==1 else (D(90),D(105))
    assert crossing(bars,side,level,stop)==(state,None if state=="wait" else "10:00")


def test_conditional_entry_next_minute_and_expires_after_fifteen():
    assert window("12:59")==("13:00","13:14")
    record = dict(day="2020-02-03",symbol="S",state="hit",approved=True,signal="2020-02-01",hit="12:59")
    p = Obj(variant="move",attempts=[record])
    def valid(stamp):
        return Portfolio.entry_check(p,"2020-02-03",{"symbol":"S"},stamp)
    assert not valid("12:59") and valid("13:00") and valid("13:14") and not valid("13:15")
    record["approved"]=False
    assert not valid("13:00")
    record.update(approved=True,state="ambiguous")
    assert not valid("13:00")
    p.variant="turn"
    assert not valid("10:00") and valid("10:01") and not valid("10:16")


@pytest.mark.parametrize("side",[-1,1])
def test_relative_requires_all_observations_and_index_direction(side):
    bars = [Obj(close=D(100+2*side*i)) for i in range(21)]
    index = [100+side*i for i in range(21)]
    assert relative(bars,index)==side
    assert not relative(bars,index[:-1])
    assert not relative(bars,[100]*21)
    index[7]=None
    assert not relative(bars,index)


@pytest.mark.parametrize("version",["turn","fib","add","fail","rs","move","fixed","early"])
def test_gate_for_new_positions_and_dividend_exclusion(version):
    note = dict(excluded=False,pa=True,side=-1,inside=True,zone={"low":12},fail=-1,simple=False,rs=-1)
    assert setup(note,version)==-1
    assert not setup(dict(note,excluded=True),version)
    if version in ("fib","add"):
        assert not setup(dict(note,zone=None),version)
    if version=="early":
        assert not setup(dict(note,simple=True),version)
    if version=="rs":
        assert not setup(dict(note,rs=1),version)


def test_hours_reject_bad_extremes_and_volume():
    rows = [("10",102,104,101,103,200),("11",103,105,99,101,25)]
    day = dict(open=102,high=105,low=99,close=101,volume=225)
    assert roll(rows)==list(day.values()) and matches(rows,day)
    assert not matches(rows,dict(day,volume=250)) and not matches(rows,dict(day,close=103))


def test_no_overnight_alert_replay():
    alerts = [dict(known="2025-06-03 "+t+":00",size=sz,symbol="X",side=1)
              for t,sz in [("22:00",8),("17:00",2),("15:00",2)]]
    ready,stats = pub.watch(alerts)
    assert stats["8H"]==dict(seen=1,eligible=0)
    assert list(ready.values())==["2025-06-03 15:00:00"]


def test_preregistered_matrix_has_matching_controls():
    grid = list(lab.grid())
    keys = {t.key for t in grid}
    assert len(keys)==len(grid)==360
    assert sum(t.case=="base" for t in grid)==252
    assert all(t.reference in keys for t in grid)
    assert all(t.side=="both" and t.leverage==1 for t in grid if t.period!="all")
    assert digest(lab.DOC.read_text(encoding="utf8"))==lab.PROTOCOL


def test_paired_interval_uses_correct_calendar_and_last_block():
    same = [100]*68
    assert pub.interval(same,same)==dict(mean=0,low=0,high=0)
    up = [100*1.001**i for i in range(68)]
    assert pub.interval(up,same)==dict(mean=25.2,low=25.2,high=25.2)
    assert pub.interval(same,up)["high"]<0
    with pytest.raises(ValueError):
        pub.interval(same[:-1],up)
    with pytest.raises(ValueError):
        pub.interval([100,0],[100,100])


def test_deals_match_costs_and_open_position():
    e = dict(time="10:05",kind="entry",side=-1,symbol="S",source="S/2020",quantity=10,
             model="pa_turn",held=10,fee="1",amount="999")
    buy = dict(e,source="B/2020",symbol="B",side=1,amount="101")
    events = [e,buy,dict(e,kind="borrow",amount="3"),dict(e,kind="dividend",amount="10"),
              dict(e,kind="exit",amount="961",held=0,reason="PA")]
    day = dict(day="2021",events=events,short_net="25",long_net="9")
    rows = pub.trades("test",[day],{"S":95,"B":11})
    assert rows[0]["pnl"]==25 and rows[1]["pnl"]==9
    assert pub.sensitivity(rows,dict(net_pct=.034))["without_top_pct"]==.009
    with pytest.raises(ValueError):
        pub.trades("test",[day],{"S":95,"B":15})


def test_passive_respects_budget_lots_participation_and_minutes():
    q = Obj(observed=True,lot=10,tick=D(".01"),available=1000,open=D(100))
    bars = [(t,100,101,99,100) for t in ("10:00","10:01","10:07","10:16")]
    fill = pa_hold.acquire(q,bars,"investor",D(1500))
    assert len(fill)==1 and fill[0]["time"]=="10:01" and fill[0]["quantity"]==10
    assert not pa_hold.acquire(q,bars,"trader",D(500))


def test_publication_integrity_and_no_arbitrary_download(tmp_path,monkeypatch):
    monkeypatch.setattr(api,"HOME",tmp_path)
    app=FastAPI()
    app.include_router(api.router)
    client=TestClient(app)
    assert client.get("/pa-moex").status_code==404
    assert client.post("/pa-moex").status_code==405
    assert client.get("/pa-moex/files/other").status_code==404
    report = dict(version=lab.VERSION,protocol=lab.PROTOCOL,through="2026-12-26",source=lab.SOURCE,
        hours=lab.HOURS,admission=False,results={t.key:{} for t in lab.grid()},
        files=dict.fromkeys(api.FILES,sha256(b"ready").hexdigest()))
    key=digest(report)
    (tmp_path/"published").write_text(key)
    dest=tmp_path/key
    dest.mkdir()
    (dest/"report.json").write_bytes(encode(report))
    (dest/"zones.csv").write_bytes(b"ready")
    assert client.get("/pa-moex/files/zones.csv").content==b"ready"
    (dest/"zones.csv").write_bytes(b"changed")
    assert client.get("/pa-moex/files/zones.csv").status_code==503
    (tmp_path/api.HOLD).mkdir()
    (tmp_path/api.HOLD/"hold.json").write_bytes(b"{}")
    assert client.get("/pa-moex").status_code==503
    (dest/"report.json").write_bytes(b"{}")
    assert client.get("/pa-moex/files/summary.csv").status_code==503


def test_evening_transfer_only_in_supplement_and_only_next_primary():
    from research import pa_intraday_check as extra
    market = Obj(main={"2022-02-25","2022-03-24","2022-03-25"},ready={})
    signals = [dict(known=d+" 22:00:00",size=n,symbol="X",side=1)
               for d,n in [("2022-02-25",8),("2022-03-25",8),("2022-03-24",4)]]
    extra.next_morning(market,signals)
    assert market.ready=={("X","2022-03-24","8H",1):"10:00"}
    assert len(list(extra.grid()))==40


@pytest.mark.parametrize("side",[-1,1])
def test_counter_signal_exit_only_in_the_right_zone(side):
    from unittest.mock import patch
    p = Portfolio.__new__(Portfolio)
    p.book = {"X":Obj(model="pa_turn",side=side)}
    p.variant,p.exit,p.reasons = "fib_exit",{},{}
    p.v = Obj(main=["d"],number={"d":9},notes={"d":{"X":dict(pa=True,excluded=False,side=-side,zone=None)}})
    p.turn_due = {"X":11}
    with patch("backtesting.short_lab.Experiment.decide"):
        p.decide("d",{})
        assert not p.exit
        p.v.notes["d"]["X"].update(zone={"low":90},side=side)
        p.decide("d",{})
        assert not p.exit
        p.v.notes["d"]["X"].update(side=-side)
        p.decide("d",{})
        assert p.exit=={"X":"Сигнал"} and p.reasons=={"X":"d"}


def test_no_early_exit_override_of_scheduled_close():
    from unittest.mock import patch
    p = Portfolio.__new__(Portfolio)
    p.variant,p.exit,p.reasons = "exit",{},{}
    p.book = {"X":Obj(model="pa_turn",side=1)}
    p.turn_due = {"X":10}
    p.v = Obj(main=["d"],number={"d":9},notes={"d":{"X":dict(pa=True,excluded=False,side=-1)}})
    with patch("backtesting.short_lab.Experiment.decide"):
        p.decide("d",{})
    assert p.exit and not p.reasons
