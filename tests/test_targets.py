"""Граничные случаи H4. Не требует локальных архивов."""
from datetime import date,timedelta
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from backtesting.pa_moex import Test as Trial
from backtesting.targets import Targets
from research.target_report import following, stats_after
from research.target_study import config,grid
from risk.shorts import Holding
from trend_models.fractal_stop import Pivot
from trend_models.targets import Swing, interval, swings, targets, tranche

DAY="2023-02-01"


@pytest.mark.parametrize("n,wanted",[(1,0),(2,0),(3,1),(4,1),(5,2),(6,2),(10,3),(16,5),(24,7)])
def test_whole_lots(n,wanted):
    assert tranche(n*10,10)==wanted*10
    assert n>2*wanted
    with pytest.raises(ValueError):
        tranche(n*10-1,10)


@pytest.mark.parametrize("side",[1,-1])
def test_orders_round_outside_and_keep_remainder(side):
    plan,why=targets("pieces",D(100),D("2.02"),100,10,D(".05"),side)
    assert not why and plan==[(100+side*D("2.05"),30),(100+side*D("4.05"),30)]
    for n in (1,2,3,5):
        goal,_=targets("tp"+str(n),D(100),D(2),100,10,D(".01"),side)
        assert goal==[(100+2*n*side,100)]
    assert not targets("split",D(100),D(5),20,10,D(".01"),side)[0]


def test_projection_is_known_after_two_bars_and_ignores_future():
    days=[(date.fromisoformat(DAY)+timedelta(days=i)).isoformat() for i in range(10)]
    series={d:dict(high=109,low=101) for d in days}
    points=[Pivot(1,24,days[2]+" 00:00",days[5]+" 00:00",D(100),None,None),
            Pivot(-1,24,days[4]+" 00:00",days[7]+" 00:00",D(110),None,None)]
    assert not swings(iter(points),days[:6],series)
    leg=swings(iter(points),days,series)[days[6],1]
    assert targets("fib1618",D(109),D(5),10,1,D(".05"),1,leg)[0]==[(D("116.20"),10)]
    series[days[-1]]["high"]=140
    result=swings(iter(points),days,series)
    assert result[days[6],1]==leg
    assert not targets("fib1618",D(110),D(5),10,1,D(".05"),1,result[days[-1],1])[0]
    short=Swing("a","b",D(110),D(100),D(99))
    assert targets("fib1272",D(101),D(4),10,1,D(".05"),-1,short)[0]==[(D("97.25"),10)]
    assert not targets("fib1272",D(95),D(4),10,1,D(".05"),-1,short)[0]


@pytest.mark.parametrize("side",[1,-1])
def test_adaptation_and_reverse_lock(side):
    assert interval(8,side,1,side,0,False)==8
    assert interval(8,side,2,side,0,False)==24
    assert interval(24,side,2,0,1,False)==4
    assert interval(24,side,3,side,3,False)==4
    assert interval(4,side,3,side,0,False)==24
    assert interval(4,side,1,0,2,True)==2
    assert interval(8,side,0,-side,0,False)==2
    assert interval(2,side,4,side,0,False)==2


def simulate(rows,rule="split",side=1):
    bars=[("10:01",100,110,99,10000)] if side>0 else [("10:01",100,101,90,10000)]
    # Край минуты входа не должен давать исполнение цели.
    v=NS(number={DAY:1},actions=lambda *_:{},settled={DAY:DAY},levels={("SBER",8):{}},atr={})
    tape=NS(rows=lambda *_:bars+rows)
    acc=Targets(v,tape,Trial("all","investor",version=rule))
    pos=Holding("SBER",side,"channel","SBER/2023-01-31",D(100-side*4),D(100),10,D(".01"),"S")
    acc.execute(DAY,"SBER",(pos,dict(qty=100,low=D(95),high=D(105))))
    return acc,pos


@pytest.mark.parametrize("side",[1,-1])
def test_simultaneous_stop_and_target_uses_prior_guard(side):
    acc,p=simulate([("10:02",100,112,90,5000),("10:03",100,102,98,5000)],side=side)
    assert not p.quantity and acc.events[-1]["reason"]=="Защита"
    assert not any(x["kind"]=="target" for x in acc.log)


def test_both_targets_in_one_minute_can_only_be_sold_later_with_capacity():
    acc,p=simulate([("10:02",105,111,101,6000),("10:03",104,105,102,210),
                    ("10:04",105,106,103,9000)])
    assert [e["time"] for e in acc.log if e["kind"]=="target"]==["10:02","10:02"]
    assert [(e["time"],e["quantity"]) for e in acc.events if e.get("reason")=="Часть"]==[
        ("10:03",20),("10:04",40)]
    assert p.quantity==40


def test_price_can_gap_through_stop_after_take_signal():
    acc,p=simulate([("10:02",105,110,101,6000),("10:03",95,96,92,9000),
                    ("10:04",93,94,91,9000)],"tp1")
    assert not p.quantity and acc.events[-1]["reason"]=="Защита"
    assert acc.events[-1]["price"]<D(95)


def test_no_same_bar_fill_full_tp():
    acc,p=simulate([("10:02",105,110,101,6000),("10:03",101,102,99,9000)],"tp2")
    assert not p.quantity and acc.events[-1]["reason"]=="Тейк-профит"
    assert acc.events[-1]["time"]=="10:03" and acc.events[-1]["price"]<D(105)


def test_wait_for_actual_sessions_and_do_not_include_exit_high():
    days=["2022-02-25","2022-03-24","2022-03-25","2022-03-28"]
    bars={d:dict(close=97,high=101,low=95) for d in days}
    bars[days[0]]["high"]=200
    x=dict(end=days[0]+" 17:00",side=-1,entry=99,best=96)
    obs=following(days,bars,{days[1]},x,100)
    assert obs[0]["day"]==days[1] and obs[1]["new_peak"] and obs[0]["pct"]==3
    assert obs[0]["action"] and obs[0]["adverse"]==1 and obs[2]["state"]=="pending"
    stat=stats_after([dict(after=obs)])
    assert stat[0]["positive"]==1 and stat[2]["count"]==0 and stat[2]["pending"]==1
    del bars[days[2]]
    assert following(days,bars,set(),x,100)[1]["state"]=="gap"


def test_registered_cases_are_unique_and_include_2022():
    cases=list(grid())
    assert len(cases)==len(set(config()["tests"]))==404
    assert sum(t.period=="2022" for t in cases)==32


@pytest.mark.parametrize("offset,price,ok",[(0,105,False),(1,105,True),(5,101,True),(6,111,False),(2,100,False)])
def test_reentry_requires_close_above_exit_high_and_five_days(offset,price,ok):
    acc,_=simulate([("10:02",100,101,90,5000),("10:03",100,101,99,5000)],"again")
    day=(date.fromisoformat(DAY)+timedelta(days=offset)).isoformat()
    acc.v.rows={"SBER":{DAY:dict(high=100)}}
    acc.v.blocked=set()
    acc.v.number[day]=1+offset
    acc.retry(day,{"SBER":D(price)})
    assert bool(acc.pending)==ok
    if ok:
        assert acc.parents["SBER/"+day]=="SBER/2023-01-31"
        assert not acc.retest


def test_cancel_repeat_on_existing_signal():
    acc,_=simulate([("10:02",100,101,90,5000),("10:03",100,101,99,5000)],"again_parts")
    acc.v.rows={"SBER":{DAY:dict(high=100)}}
    acc.v.blocked=set()
    acc.v.number["2023-02-02"]=2
    acc.pending["SBER"]=(1,"average",DAY,D(96))
    acc.retry("2023-02-02",{"SBER":D(110)})
    assert not acc.retest and not acc.parents
    assert acc.pending["SBER"][1]=="average"


def test_api_protects_release_and_fails_closed(tmp_path,monkeypatch):
    from web.routers import targets as api
    from fastapi import HTTPException
    monkeypatch.setattr(api,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        api.page()
    assert err.value.status_code==404
    monkeypatch.setattr(api,"load",lambda:({"assets":{"SBER.json":"z"}},"id"))
    for name,version,status in [("../SBER.json","id",404),("SBER.json","old",409),("SBER.json","id",503)]:
        with pytest.raises(HTTPException) as err:
            api.payload(name,version)
        assert err.value.status_code==status
