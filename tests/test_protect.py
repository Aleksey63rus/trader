"""Проверки H5 без локальных рыночных архивов."""
from datetime import date,timedelta
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from backtesting.pa_moex import Test as Trial
from backtesting.protect import Minute, RULES, REF
from research.protect_study import grid, config
from research.protect_wide import normalize_m5, grid as panel
from risk.shorts import Holding
from trend_models.fractal_stop import Pivot
from trend_models.price_action import candles
from trend_models.protect import confirmation, snapshots, Snapshot, objective, protected

DAY = "2023-02-01"
PREV = "2023-01-31"
SYMBOL = "SBER"
TICK = D(".01")


def test_registered_matrix():
    assert config()["tests"]==[t.key for t in grid()]
    for cases,count in ((grid(),576),(panel(False),360),(panel(True),144)):
        assert len({t.key for t in cases})==count
    assert set(RULES)==set(REF) and set(REF.values())<=set(RULES)


@pytest.mark.parametrize("side",[1,-1])
@pytest.mark.parametrize("give",[20,30,40,50,100])
def test_giveback_from_best_since_entry(side,give):
    assert protected(D(100),D(100+3*side),D(4),side,TICK,give) is None
    assert protected(D(100),D(100+10*side),D(4),side,TICK,give)==D(100)+side*D(100-give)/10
    with pytest.raises(ValueError):
        protected(D(100),D(98),D(4),side,TICK,-1)


def test_daily_prefix_and_expiry():
    rows = [(str(date(2021,1,1)+timedelta(days=i)),100,120 if i==2 else 110,
             80 if i==2 else 90,100) for i in range(64)]
    observed = list(snapshots(candles(rows),set()))
    assert not observed[3].ceilings and observed[4].ceilings==(120,) and observed[4].floors==(80,)
    assert observed[13].atr is None and observed[14].atr==D(13*20+40)/14
    assert observed[61].ceilings and not observed[62].ceilings
    rows[20]=(rows[20][0],100,130,70,100)
    changed = list(snapshots(candles(rows),set()))
    assert changed[:20]==observed[:20] and not changed[20].ceilings and not changed[20].floors


@pytest.mark.parametrize("side",[1,-1])
@pytest.mark.parametrize("trend",[-1,0,1])
def test_dynamic_target_symmetric_and_limited(side,trend):
    snap = Snapshot(DAY,D(3),trend,(),(),None)
    px,m,cap = objective(snap,D(100),D(5),side,TICK)
    assert m==3+side*trend and px==100+side*3*m and cap is None
    snap = Snapshot(DAY,D(3),trend,(D(94),D(99),D("94.99")),(D(102),D(111),D("105.01")),None)
    px,m,cap = objective(snap,D(100),D(5),side,D(".05"))
    assert cap==D(100)+side*D("5.01") and px==100+side*D("5.05")
    assert objective(None,D(100),D(5),side,TICK)==(None,None,None)


def simulate(rule,rows,points=()):
    v = NS(number={DAY:1},actions=lambda *_:{},settled={DAY:DAY},blocked=set(),rows={SYMBOL:{DAY:dict(high=102)}},
           context={(SYMBOL,PREV):Snapshot(PREV,D(2),0,(),(),None)},levels={(SYMBOL,8):{(DAY,1):points}},atr={})
    tape = NS(rows=lambda *_:[("10:01",100,115,99,10000),*rows])
    acc = Minute(v,tape,Trial("all","investor",version=rule))
    pos = Holding(SYMBOL,1,"channel",SYMBOL+"/"+PREV,D(96),D(100),10,TICK,"S")
    acc.execute(DAY,SYMBOL,(pos,dict(qty=100,low=D(95),high=D(105))))
    return acc,pos


def test_relay_waits_for_new_confirmation_after_one_r():
    def pivot(t):
        return t,Pivot(1,8,PREV+" 09:00",DAY+" "+t,D(103),D(102),PREV+" 01:00")
    acc,pos = simulate("relay",[("10:02",100,101,99,5000),("10:03",101,106,100,5000),
                                ("10:04",104,105,103,5000)],[pivot("10:02"),pivot("10:03"),pivot("10:04")])
    assert pos.stop==D("101.99") and pos.quantity==100
    assert [x["time"] for x in acc.log if x["kind"]=="move"]==["10:03","10:04"]


@pytest.mark.parametrize("rule",["profit","give30","relay","target"])
def test_old_stop_before_any_new_target_or_protection(rule):
    acc,pos = simulate(rule,[("10:02",100,112,95,5000),("10:03",93,95,92,5000)])
    assert pos.quantity==0 and acc.events[-1]["reason"]=="Защита"
    assert not any(e["kind"] in ("arm","target","move") for e in acc.log)


def test_giveback_does_not_sell_inside_activation_bar():
    acc,pos = simulate("give30",[("10:02",102,111,98,5000),("10:03",107,110,106,5000),("10:04",103,104,102,9000)])
    assert pos.quantity==0 and acc.events[-1]["time"]=="10:04"
    assert acc.events[-1]["reason"]=="Защита" and acc.events[-1]["price"]<pos.stop


def test_repricing_cannot_use_target_behind_close_or_cancel_touched_order():
    acc,pos = simulate("target",[])
    acc.v.context[SYMBOL,DAY] = Snapshot(DAY,D(1),-1,(),(),None)
    original = acc.levels[pos.source]
    acc.plan_target(pos,DAY,DAY,"",D(105))
    assert acc.levels[pos.source]==original
    acc.plan_target(pos,DAY,DAY,"",D(101))
    assert acc.levels[pos.source]!=original
    assert acc.cross(DAY,pos,("10:03",101,106,101,5000))
    acc.plan_target(pos,DAY,DAY,"",D(101))
    assert not acc.levels[pos.source] and acc.requested[pos.source]==100


@pytest.mark.parametrize("rule,pa,fr,ok",[("again",0,0,1),("repa",0,1,0),("refrac",1,0,0),
    ("either",0,1,1),("both",1,0,0),("both",1,1,1),("union",1,0,1)])
def test_retry_combinations(rule,pa,fr,ok):
    assert confirmation(rule,pa,fr)==bool(ok)


@pytest.mark.parametrize("age,center,ok",[(1,0,False),(2,1,True),(5,1,True),(6,3,False)])
def test_retry_expiry_and_evidence_since_stop(age,center,ok):
    acc,pos = simulate("refrac",[("10:02",99,100,90,5000),("10:03",93,95,92,5000)])
    day = lambda n:str(date.fromisoformat(DAY)+timedelta(days=n))
    d = day(age)
    acc.v.number[d] = 1+age
    acc.v.levels[SYMBOL,8][d,1] = [("17:00",Pivot(1,8,day(center)+" 09:00",d+" 17:00",D(100),None,None))]
    acc.reconsider(d,SYMBOL,acc.watchlist[SYMBOL],{SYMBOL:D(110)})
    assert bool(acc.pending)==ok
    if ok:
        assert acc.parents[SYMBOL+"/"+d]==pos.source


def test_payment_filter_keeps_both_spellings_and_excludes_other():
    right = lambda name:NS(level=name)
    v = NS(rights={DAY:{i:right(k) for i,k in enumerate(("M5","М5","один","оба","Эмитент"))}})
    normalize_m5(v)
    assert [x.level for x in v.rights[DAY].values()]==["М5","М5","один","оба","Эмитент"]


def test_h5_bad_release_is_not_served(tmp_path,monkeypatch):
    from web.routers import protect as api
    from fastapi import HTTPException
    monkeypatch.setattr(api,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        api.page()
    assert err.value.status_code==404
    monkeypatch.setattr(api,"load",lambda:({"assets":{"a.json":"x"}},"version"))
    for name,edition,status in (("../a.json","version",404),("a.json","old",409),("a.json","version",503)):
        with pytest.raises(HTTPException) as err:
            api.payload(name,edition)
        assert err.value.status_code==status
