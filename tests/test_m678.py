"""Контроль границ торгов, причинности, агрегации и контроля М6–М8."""
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backtesting.m5_seven import touch
from backtesting.multi import simulate
from backtesting.pilot_metrics import outcomes
from backtesting.portfolio import Bar, Session, Dividend
from market_data.m5_depth import primary_tape
from market_data.moex_hours import hours
from research.m678 import verify_curve
from research.m678_plan import Trial, grid, RANGES, record, ledger, register
from risk.targets import Target, combine, confirmed_conflict
from trend_models.alternatives import rank, regime, reversion, common, statistics_by_name
from web.app import app
from web.routers import multi


@pytest.mark.parametrize("d,minute,expected",[
    ("2020-06-19","19:05",None),("2020-06-22","19:05","evening"),
    ("2021-12-03","09:49",None),("2021-12-06","09:49","morning"),
    ("2022-02-25","09:49",None),("2022-03-24","13:40",None),
    ("2022-03-31","13:40","primary"),("2022-09-12","19:04",None),
    ("2024-11-07","10:00",None),("2024-11-07","12:10","primary"),
    ("2025-01-24","09:49",None),("2025-01-27","09:49","morning"),
    ("2025-09-22","19:00","evening"),("2026-03-20","18:40",None),
    ("2026-03-23","18:54","primary"),("2026-03-23","18:55",None),
    ("2026-09-11","09:00","morning"),("2026-09-14","09:00","primary"),
    ("2026-09-14","09:49","primary"),("2026-09-14","08:59","morning"),
])
def test_calendar(d,minute,expected):
    assert hours(d,primary=True).phase(minute)==expected


def test_calendar_needs_observation():
    assert hours("2026-11-29",primary=False) is None
    assert hours("2022-03-16",primary=True) is None
    assert hours("2026-09-14",primary=True,morning=False).start=="09:10"
    assert hours("2025-03-01",primary=False,weekend=True).start=="14:10"
    assert hours("2026-09-19",primary=False,weekend=True).phase("10:00")=="weekend"
    with pytest.raises(ValueError):
        hours("2026-12-27",primary=True)
    with pytest.raises(ValueError):
        hours("2025-04-01",primary=True,weekend=True)


def test_extended_stop_tape():
    d="2026-09-14"
    records=[(d+" "+ts+":00",100,101,low,100,200,20000) for ts,low in
             [("09:00",95),("10:00",99),("18:54",92)]]
    tape=primary_tape(d,records,start="09:00",end="18:55")
    assert touch(tape["lows"],D(96),"18:55")[0]=="09:00"
    later=primary_tape(d,records[1:],end="18:55")
    assert touch(later["lows"],D(96),"18:55")[0]=="18:54"
    with pytest.raises(ValueError):
        primary_tape(d,records)


def test_reversion_confirm_time_limit_and_cancel():
    prices=[99,101]*10+[92,99]
    result=reversion(prices)
    assert result[-2:]==["flat","enter"]
    assert reversion(prices+[101])[-1]=="exit"
    assert reversion(prices+[92])[-1]=="exit"
    assert reversion(prices+[99]*10)[-2:]==["hold","exit"]
    assert reversion(prices+[80,50])[:len(result)]==result
    assert reversion(prices[:-1]+[104])[-1]=="flat"


def test_total_return_has_ex_day_and_common_dates():
    rows={"SBER":{"a":dict(close=100,segment=1),"b":dict(close=95,segment=1),"c":dict(close=95,segment=2)}}
    changes,_=statistics_by_name(rows,[dict(symbol="SBER",ex="b",amount="5")],["a","b","c"])
    assert changes["SBER"]=={"b":0}
    assert common(changes["SBER"],["a","b","c"],2,2) is None
    assert rank({"Z":(.2,100_000_000),"X":(.9,None),"A":(.2,120_000_000),
                 "L":(.8,1),"N":(None,999_000_000)})==["A","Z"]


def test_context_is_causal_and_fails_closed():
    ds=[str(date(2025,1,1)+timedelta(days=i)) for i in range(100)]
    index={day:500-i for i,day in enumerate(ds)}
    first=regime(index,ds)
    assert first[ds[59]]["direction"]=="unknown"
    assert first[ds[60]]["reduce"]
    index[ds[66]]=None
    later=regime(index,ds)
    assert all(first[d]==later[d] for d in ds[:66])
    assert not later[ds[89]]["reduce"] and later[ds[89]]["direction"]=="unknown"


NOW=datetime(2026,11,1,10)
T=Target("SBER","average","a",10,"Вход",NOW,NOW+timedelta(days=1))


def test_merge_does_not_multiply_votes():
    votes=[replace(T,model=m) for m in ("average","channel","momentum")]
    result=combine("SBER",6,votes,NOW,{"Сектор":8})
    assert result["delta"]==2 and len(result["groups"])==1
    assert combine("SBER",6,[*reversed(votes),T],NOW,{"Сектор":8})==result
    assert combine("SBER",8,votes,NOW,{"Сектор":8})["delta"]==0
    assert combine("SBER",6,votes,NOW,{"Сектор":4})["delta"]==0
    with pytest.raises(ValueError):
        combine("SBER",6,[T,replace(T,lots=12)],NOW,{})


def test_conflict_horizon_stale_and_protection():
    both=[T,replace(T,model="strength",lots=0)]
    assert combine("SBER",6,both,NOW,{})["conflict"]
    assert combine("SBER",6,both,NOW,{})["delta"]==0
    assert combine("SBER",6,both,NOW,{},protective=True)["delta"]==-6
    for bad in [replace(T,horizon="W"),replace(T,known=NOW+timedelta(minutes=1)),replace(T,expires=NOW),
                replace(T,eligible=False),replace(T,symbol="GAZP")]:
        assert combine("SBER",0,[bad],NOW,{})["delta"]==0


def test_te_must_exist_and_be_confirmed_when_decision_was_made():
    item=dict(kind="map",frame="W",symbol="SBER",known=NOW,captured=NOW,confirmed=True,
              direction="down",method="TE-2026-12-guide7",valid=True)
    assert confirmed_conflict([item],"SBER",NOW) is True
    assert confirmed_conflict([item,dict(item,direction="up")],"SBER",NOW) is None
    for change in [dict(known=NOW+timedelta(days=1)),dict(kind="replay"),dict(confirmed=False),
                   dict(captured=NOW+timedelta(days=1)),dict(frame="D"),dict(valid=False)]:
        assert confirmed_conflict([dict(item,**change)],"SBER",NOW) is None


def test_split_sale_counts_only_one_position():
    def sale(n):
        return dict(kind="sell",symbol="SBER",pnl=D(n))
    assert outcomes([dict(events=[sale(10)],shares={"SBER":3}),
                     dict(events=[sale(-1),sale(3)],shares={})])==[D(12)]


def test_lab_streams_are_isolated_and_idempotent(tmp_path):
    file=tmp_path/"book.sqlite"
    k,streams=register("abc",tmp_path,file)
    assert register("abc",tmp_path,file)==(k,streams)
    assert ledger.audit(file)["events"]==12
    trials=[t for p in RANGES for t in grid(p)]
    assert len(set(t.key for t in trials))==len(trials)==213
    assert all(t.reference in {a.key for a in trials} for t in trials)
    record(streams["A"],trials[0],None,"Тест",file)
    assert ledger.audit(file)["events"]==13


def small_market():
    from research.m678_plan import NAMES
    days=["2026-09-14","2026-09-15","2026-09-16"]
    schedule,rows,nine=[],{},{}
    for i,d in enumerate(days):
        q=Bar(lot=1,tick=".01",open=100,high=100,low=100,close=100,
              issuer="SBER",sector="BANK",group="BANK",available=100000,floor=".01",ceiling=1000)
        for s in NAMES:
            nine[s,d]=q
        session=Session(opens=d+"T10:00",closes=d+"T18:55",main=bool(i),bars={"SBER":q} if i else {},
                        settles=days[i+1] if i<2 else "2026-09-17",
                        dividends={"D":Dividend(symbol="SBER",per_share=1)} if i==2 else {})
        schedule.append((d,{"SBER":D(100)},session))
        rows[d]={"events":[]}
    def states(t,s,d):
        return {"mean":"enter" if d==days[0] else "hold"}
    def lows(s,d,early):
        return [["09:00",950000,940000,100000]] if early else []
    return SimpleNamespace(nine=nine,rows={"SBER":rows},lows=lows,schedule=lambda t:schedule,state=states,
                           settled=dict(zip(days,days[1:]+["2026-09-17"])),f=None)


def test_early_stop_never_fires_before_purchase_and_cash_reconciles():
    market=small_market()
    t=Trial("shift","mean")
    curve,owners=simulate(market,t)
    assert curve[1]["shares"]["SBER"]>0 and not curve[2]["shares"]
    assert [e["time"] for r in curve for e in r["events"] if e["kind"] in ("buy","sell")]==["10:00","09:00"]
    def lookup(s,ts):
        return (D(95),D(94),100000) if "09:00" in ts else (D(100),D(100),100000)
    result=verify_curve(market,t,curve,owners,lookup)
    assert result["rights"]==result["stops"]==1
    assert result["by_model"]["mean"]==float(curve[-1]["equity"]-100000)
    curve[1]["cash"]+=1
    with pytest.raises(ValueError):
        verify_curve(market,t,curve,owners,lookup)


def test_unverified_report_is_not_served(tmp_path,monkeypatch):
    monkeypatch.setattr(multi,"HOME",tmp_path)
    client=TestClient(app)
    assert client.get("/multi").status_code==404
    assert client.get("/multi/files/book.sqlite").status_code==404
    (tmp_path/"published").write_text("../other")
    assert client.get("/multi").status_code==503
    assert client.get("/multi/files/trades.csv").status_code==503
