"""H11. Синтетические ряды без сетевых запросов и данных рабочего места."""
from datetime import date, timedelta
import pytest

from backtesting.structure import path
from backtesting.transition import Extension, adjusted, captured, room
from research.transition_check import decision
from research.transition_minutes import partition
from trend_models.price_action import candles
from trend_models.transition import (aligned, asof, boundary, distance_bases, held,
    milestone, state_rows, structure, votes, weekly)
from trend_models.rotation import Node


def test_weekend_and_open_week_not_backdated():
    ds = [(date(2026,7,1)+timedelta(days=i)).isoformat() for i in range(19)]
    bars = [(d,120+i,80-i) for i,d in enumerate(ds)]
    a = list(weekly(bars))
    assert a[0]==("2026-07-13",131,69)
    assert list(asof(a,ds[:13]))[-2:]==[(None,None),(None,"2026-07-13")]
    assert list(asof(weekly(bars[:13]),ds[:13]))==list(asof(a,ds[:13]))


def test_confirmation_and_broken_level_do_not_look_ahead():
    prices = [100,101,102,110,105,104,102,99,100,104,111,115,118,117,116]
    bars = candles((f"2025-02-{i:02}",p,p+1,p-1,p+.5) for i,p in enumerate(prices,1))
    states = list(state_rows(bars))
    for i in range(1,len(bars)):
        assert list(state_rows(bars[:i]))==states[:i]
    assert not states[5]["ceiling"] and states[6]["ceiling"]==[111]
    assert 111 not in states[10]["ceiling"] and states[10]["cross"]==1
    assert states[10]["d1"] is None
    assert structure([]) is None


def test_horizon_votes_and_opposite_boundary():
    x = dict(w1=None,d1=0,h4=1,h8=1)
    assert votes(x,1)==(2,0) and aligned(x,1)
    assert not aligned(dict(x,w1=-1,d1=-1),1)
    before = [Node(i,i+3,(-1)**i,v) for i,v in enumerate([120,80,110,87,109])]
    assert boundary(before,1,1)==110
    assert boundary(before,2,-1)==87
    assert boundary(before,4,-1) is None


@pytest.mark.parametrize("side",[1,-1])
def test_confirmation_requires_two_strict_closes_and_new_bar(side):
    assert not held([100+side],100,side)
    assert not held([100,100+side],100,side)
    assert held([100+side,100+2*side],100,side)
    assert milestone([("a",100+side),("b",100),("c",100+side),("d",100+side)],100,side,2)=="d"


def test_volatility_excludes_breach_and_substitutes_old_candle():
    bars = candles((f"2026-03-{i:02}",100,110 if i>=21 else 101,99,100)
                   for i in range(1,23))
    assert distance_bases(bars,19)==(None,None)
    assert distance_bases(bars,20)==(2,2)
    short,atr = distance_bases(bars,21)
    assert short==2 and atr>2


@pytest.mark.parametrize("side",[1,-1])
def test_gate_waits_for_record_then_activates_next_hour(side):
    gate = Extension(side,100)
    gate.complete("10",104,96)
    gate.offer(100-5*side,"11","09")
    gate.complete("11",104,96)
    assert gate.activate("12",100-8*side) is None
    gate.complete("12",106 if side>0 else 103,95.5 if side>0 else 94)
    with pytest.raises(ValueError):
        gate.activate("12",100-8*side)
    assert gate.activate("13",100-8*side)==(100-5*side,"11","09")
    assert gate.proof=={"13":"12"}


def test_broken_fractal_never_promoted_even_on_fresh_high():
    gate = Extension(1,100)
    gate.offer(98,"11","10")
    gate.complete("11",105,97)
    gate.offer(98,"11","10")
    gate.complete("12",106,102)
    assert not gate.activate("13",92)


def trade():
    days = [f"2024-04-0{i}" for i in range(1,6)]
    order = dict(id="example",symbol="X",owner="sweep",tick=.01,lot=1,start=days[0],
                 end=days[-1],day="2024-03-29",tag="11:00",px=100,quantity=10,sl=97,
                 risk=30,fee=0,side=1)
    stream = {d:dict(member=True,rights=0,borrow=0,close=99,factor=1,exits=[],market=0,
                     events={"8":[]},bars=[["11:00",100,102,98,10000]]) for d in days}
    return order,days,stream


def test_early_exit_uses_next_session_and_loses_to_stop():
    c,d,t = trade()
    out = path(c,d,t,"investor",0,early=True)
    assert out["reason"]=="Нет импульса" and out["exit"]==d[3]+" 11:00"
    t[d[2]]["bars"][0][2]=104
    assert path(c,d,t,"investor",0,early=True)["reason"]=="Горизонт"
    t[d[2]]["bars"][0][3]=96
    assert path(c,d,t,"investor",0,early=True)["reason"]=="SL"


def test_integrated_extension_evidence_and_no_retroactive_stop():
    c,d,t = trade()
    t[d[1]]["events"]["8"]=[[1,"11:00",d[1]+" 11:00",99,d[0]+" 12:00"]]
    t[d[1]]["bars"][0][3]=99.5
    t[d[2]]["bars"][0][2:4]=[104,99.5]
    gate = Extension(1,100)
    result = path(c,d,t,"investor",8,extension=gate)
    assert result["changes"][-1][0]==d[3]+" 11:00"
    assert result["last"]==98.98 and result["reason"]=="SL"
    assert gate.proof=={d[3]+" 11:00":d[2]+" 11:00"}


@pytest.mark.parametrize("side",[1,-1])
def test_nearest_known_barrier_and_costs(side):
    c = dict(owner="sweep",side=side,tick=.5,lot=1,threshold=100-.5*side,priority=20,
             levels={"local":100-4*side,"atr":1},decision={"fixed":{"stop":"own","frame":8}})
    x = dict(ceiling=[100,110,130],floor=[100,90,80],aligned=True)
    v = room(c,x,[],"investor")
    assert v["initial_sl"]==100-5*side and v["room"]==2 and v["net_room"]<2
    assert room(c,dict(x,ceiling=[],floor=[]),[],"investor")["net_room"] is None
    assert adjusted(c,x,None,bonus=True,soft=True)["priority"]==30
    assert adjusted(c,x,2,soft=True)["priority"]==10 and c["priority"]==20


def test_capture_preserves_losses_and_prohibits_double_count():
    a = dict(qty=1,mfe=30,price=70,exit_price=75,side=1,r=.5,reason="SL")
    b = dict(a,mfe=0,side=-1,exit_price=73,r=-.3)
    assert captured([a,b])["capture"]==pytest.approx(100*2/30,abs=.0001)
    assert captured([b])["capture"] is None


def test_replacement_needs_both_metrics_each_time():
    scores = {f"{p}/{f}/both/{k}":dict(pct=10+(k=="main"),dd=5)
              for p in ("C","all") for f in ("investor","trader") for k in ("control","base","main")}
    assert all(q["passed"] for q in decision({"scores":scores}))
    scores["C/investor/both/main"]["dd"]=5.01
    assert sum(q["passed"] for q in decision({"scores":scores}))==6


def test_unverified_minute_volume_not_scaled_or_used():
    d="2026-09-11"
    rows=[(d+" 10:00:00",10,11,9,10,100)]
    h={rows[0][0]:dict(open=10,high=11,low=9,close=10,volume=101)}
    valid,missing=partition(rows,h,d)
    assert "10:00" not in valid and d+" 10" in missing
    h[rows[0][0]]["volume"]=100
    assert partition(rows,h,d)[0]["10:00"][-1]==100


def test_report_requires_pinned_local_inputs(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from web.routers import transition
    monkeypatch.setattr(transition,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as exc:
        transition.page()
    assert exc.value.status_code==404
    (tmp_path/"published").write_text("../not-a-version")
    with pytest.raises(HTTPException) as exc:
        transition.page()
    assert exc.value.status_code==503
    monkeypatch.setattr(transition,"edition",lambda:({"files":{"plans.csv":"bad"}},"id"))
    for name,ver,code in (("unknown","id",404),("plans.csv","old",409),("plans.csv","id",503)):
        with pytest.raises(HTTPException) as exc:
            transition.download(name,ver)
        assert exc.value.status_code==code


def test_report_exposes_only_available_event_dates():
    from research.transition_publish import charts
    ds=["2026-01-12","2026-01-13","2026-01-14","2026-01-15"]
    fields="open high low close relative w1 d1 h8 h4 top bottom warning cross pa center value week time8 time4"
    rows=[dict.fromkeys(fields.split()) | dict(day=d,symbol="A") for d in ds]
    rec=dict(id="a",symbol="A",side=1,day=ds[0],lag=2,pa=[],level=101,outer=108,
             held=True,check=ds[2],outer_held=ds[3])
    out=charts(dict(returns=[rec],tests=[],timeline=rows),dict(rooms={"investor":{"a":{}}}))
    assert [[m["kind"] for m in q[-1]] for q in out["A"]]==[["return"],[],["held"],["outer"]]
    assert "check" not in out["A"][0][-1][0]
