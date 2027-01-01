"""Инварианты H13. Вход, касание, задержка, перенос остатка, новое направление."""
from types import SimpleNamespace

import pytest

from backtesting.replay_minutes import Protection,first_print,replay
from backtesting.structure import execute
from research.replay_check import validate_dense
from research.replay_plans import alerts,inside
from research.replay_sources import hourly
from research.replay_study import compare,job_list

DAY = "2024-01-10"
NEXT = "2024-01-11"


def order(side=1):
    return dict(symbol="EX",start=DAY,day="2024-01-09",end=NEXT,id="q",owner="average",
         px=100.,sl=100-5*side,risk=50.,quantity=10,lot=1,side=side,tick=.01,tag="11:00",
         follow=0,fee=0.)


def session(bars):
    return dict(bars=bars,events={"4":[]},factor=1.,borrow=0.,rights=0.,member=True,
                close=100,exits=[],market=0.)


def example(rows,side=1,method="base",end=None):
    end = end or [["10:00",100,102,94,10000],["10:01",100,102,94,10000]]
    seq = {DAY:rows,NEXT:end}
    m = SimpleNamespace(calendar=[DAY,NEXT],number={DAY:0,NEXT:1},
       tape={"EX":{d:session(hourly(group)) for d,group in seq.items()}})
    source = SimpleNamespace(get=lambda s,d:seq[d])
    return replay(order(side),"investor",m,source,{},method)


def test_first_print_or_missing():
    assert first_print([["10:00"],["11:05"],["11:07"]],"11:00")=="11:05"
    with pytest.raises(ValueError):
        first_print([["12:00"]],"11:00")


@pytest.mark.parametrize("side",[1,-1])
def test_stop_active_at_entry_waits_for_next_bar(side):
    r = example([["11:00",100,110,90,1000],["11:04",97,100,95,1000]],side)
    assert r["touch"]==DAY+" 11:00" and r["exit"]==DAY+" 11:04"
    assert r["reason"]=="SL" and r["mfe"]<10


def test_partial_and_overnight_stop():
    r = example([["11:00",100,101,99,1000],["17:59",99,99,94,1000]],
        end=[["10:00",91,93,89,50],["10:01",90,90,90,1000],["10:04",89,90,88,50]])
    assert r["touch"]==DAY+" 17:59"
    assert [x[:2] for x in r["fills"]]==[[NEXT+" 10:00",5],[NEXT+" 10:04",5]]
    assert r["drag"]>0 and r["net"]<-50


def test_activation_does_not_allow_same_bar_and_ambiguous_cancels():
    c = dict(order(),owner="sweep",invalidation=95)
    budget = dict(trigger=101,lo=101,hi=102,n=10,sl=95,risk=80,reserve=1100,idea=80,rule="own")
    hit = ["10:05",100,102,96,10000]
    assert not execute(c,budget,[hit],"investor")[0]
    following = ["10:09",101.2,102,101,10000]
    assert execute(c,budget,[hit,following],"investor")[0]["tag"]=="10:09"
    assert execute(c,budget,[["10:05",100,102,94,10000],following],"investor")[1]=="Обе границы"


@pytest.mark.parametrize("side",[1,-1])
@pytest.mark.parametrize("method,multiple",[("cost",0),("half",.5)])
def test_lock_on_one_r_never_loosens(side,method,multiple):
    c = order(side)
    trail = Protection(c,None,method)
    assert trail.tighten(c["sl"],4.99)==c["sl"]
    assert trail.tighten(c["sl"],5)==100+side*multiple*5
    assert trail.tighten(100+side*4,5)==100+side*4


def test_new_floor_uses_completed_session_and_not_future_prices():
    bars = [["11:00",100,104,96,1000],["11:01",99,108,98,1000],["11:02",101,102,98,1000]]
    c = order()
    c["end"] = "2024-01-12"
    def run(hi):
        seq = {DAY:bars,NEXT:[["10:00",102,hi,101,1000],["10:01",101,102,100,1000]],
               c["end"]:[["10:00",105,110,100,1000]]}
        m = SimpleNamespace(calendar=list(seq),number={d:i for i,d in enumerate(seq)},
             tape={"EX":{d:session(hourly(group)) for d,group in seq.items()}})
        return replay(c,"investor",m,SimpleNamespace(get=lambda s,d:seq[d]),{},"half")
    a,b = run(105),run(132)
    assert a["changes"]==b["changes"]
    assert a["changes"][-1][:2]==[NEXT+" 10:00",104.]
    assert a["touch"]==NEXT+" 10:00"


def test_only_extend_days_with_possible_execution():
    minutes = SimpleNamespace(get=lambda s,d:[["10:12"]])
    t = Protection(order(),minutes)
    r = session([["10:00",100,104,99,1000]])
    assert t.session(NEXT,r,1,95,None,1.,4)==r["bars"]
    assert t.session(NEXT,r,1,95,"SL",1.,4)==[["10:12"]]
    assert t.session(NEXT,r,1,99,None,1.,4)==[["10:12"]]
    r["events"]["4"] = [[1,"10:00",NEXT+" 10:00",103,DAY+" 14:00"]]
    assert t.session(NEXT,r,1,95,None,1.,4)==[["10:12"]]


def test_wait_is_not_used_on_return():
    c = order()
    c["kind"] = "return"
    x = {"items":[c]}
    e = dict(id="q",check=NEXT,held=True,eligibility="Доступно",pa=["pin"],warning=None,lag=1)
    w = dict(c,source_id="q",id="z",day=NEXT,start="2024-01-12",held=True)
    y = dict(returns=[e],cards={"q":dict(d1=-1,h4=1,h8=0)},waits=[w])
    moves,_ = alerts(x,y)
    assert moves["now"]==[c] and moves["strong"]==[w]
    w["held"] = e["held"] = False
    again,_ = alerts(x,y)
    assert moves["now"]==again["now"] and not again["wait"]
    w["day"] = DAY
    with pytest.raises(ValueError):
        alerts(x,y)


def test_end_of_window_and_duplicate_resolution():
    assert not inside(dict(order(),through="2024-01-15"),["2024-01-01",NEXT])
    for k in ("C","all","2022","2025"):
        jobs = list(job_list(k))
        assert len(set(jobs))==len(jobs)
        assert not any(n.endswith("Flip") and s!="both" for n,m,s in jobs)


def test_no_promotion_on_tie_or_larger_drawdown():
    data = {"/".join((p,f,"both",mode,k)):dict(pct=10,dd=3,nav=110000)
            for p in ("C","all") for f in ("investor","trader")
            for mode in ("mm","hh") for k in ("base","noPL")}
    data["C/trader/both/mm/noPL"].update(nav=120000,dd=4)
    assert not any(q["passed"] for q in compare(data))
    data["C/trader/both/mm/noPL"]["dd"] = 3
    assert sum(q["passed"] for q in compare(data))==1


def test_dense_check_fails_on_changed_cash():
    result = dict(trades=[],decisions=[],curve=[],ledger=[100],changes=[])
    validate_dense(result,result)
    with pytest.raises(ValueError):
        validate_dense(result,dict(result,ledger=[101]))


@pytest.mark.parametrize("window",[5,15])
def test_wait_retries_only_within_clock_and_before_stop(window):
    from backtesting.replay_minutes import Tape
    tape = SimpleNamespace(window=window)
    c = order()
    b = dict(n=10,trigger=None,lo=99,hi=101,reserve=1100,sl=95,risk=60,idea=60,rule="own")
    miss = ["11:00",100,100,100,500]
    last = [f"11:{window-1:02}",100,102,97,2000]
    expired = [f"11:{window:02}",100,102,97,2000]
    def run(bars):
        return Tape.attempt(tape,c,b,bars,"investor",False)
    assert run([miss,last,expired])[0]["tag"]==last[0]
    assert run([miss,expired])[0] is None
    assert run([["11:01",99,99,94,500],last])[1]=="Защита нарушена при ожидании"
    assert run([["11:00",100,102,95,500],last])[0]["tag"]=="11:00"


def test_report_version_and_download_allowlist(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import replay as router
    monkeypatch.setattr(router,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        router.page()
    assert err.value.status_code==404
    (tmp_path/"published").write_text("../bad")
    with pytest.raises(HTTPException) as err:
        router.page()
    assert err.value.status_code==503
    monkeypatch.setattr(router,"edition",lambda:({"files":{"fills.csv":"bad"}},"id"))
    for name,key,code in (("other","id",404),("fills.csv","x",409),("fills.csv","id",503)):
        with pytest.raises(HTTPException) as err:
            router.download(name,key)
        assert err.value.status_code==code


@pytest.mark.parametrize("side",[1,-1])
def test_after_exit_uses_closes_and_never_counts_the_exit_session(side):
    from research.replay_check import after_exit
    calendar = ["2024-01-"+str(d) for d in [10,11,12,15,16,17,18]]
    index = {d:i for i,d in enumerate(calendar)}
    seq = {d:dict(session([["10:00",100,115,85,1000]]),close=value)
           for d,value in zip(calendar,[120,99,105,95,97,103,90])}
    record = dict(order(side),exit=DAY+" 14:03",entry=DAY+" 11:00",exit_price=100,
                  reason="SL",net=0,price=100,mfe=4,taken=-3,qty=10,gross=-30,budget=80,
                  over_risk=0,over_budget=0,borrow=0,rights=0)
    point = after_exit(record,calendar,index,seq)
    assert point["first"]==("По позиции" if side>0 else "Против")
    assert point["known"]==calendar[2] and point["at5"]==.6*side
    assert point["giveback"]==40
    seq[calendar[6]]["close"]=1000
    assert after_exit(record,calendar,index,seq)==point
    seq[NEXT]["rights"]=1
    assert not after_exit(record,calendar,index,seq)["first"]
    assert after_exit(record,calendar[:5],index,seq)["status"]=="Край истории"
