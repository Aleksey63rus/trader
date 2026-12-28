from datetime import date
from decimal import Decimal as D
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backtesting.borrow import Account
from backtesting.portfolio import Bar,Session,Dividend
from research.short_plan import Case,spec,grid
from research.short_years import design
from risk.shorts import allowed,borrow,limits,Holding,total
from trend_models.short_signals import bearish,losers


def test_registration_is_separate_and_years_disjoint():
    from research import short_recall, short_restart
    main,years=set(spec()["trials"]),set(design()["trials"])
    assert len(main)==808 and len(years)==1620 and not years&main
    assert all(t.reference in main for t in grid())
    recall=set(short_recall.design()["trials"])
    restart=set(short_restart.design()["trials"])
    assert len(main|years|recall|restart)==2496
    assert all(t.reference in restart for t in short_restart.cases())


@pytest.mark.parametrize("day,stamp,ok",[
    ("2022-02-24","10:59",True),("2022-02-24","11:00",False),("2022-03-24","10:10",False),
    ("2022-05-31","23:59",False),("2022-06-01","00:00",True)])
def test_no_opening_during_ban(day,stamp,ok):
    assert allowed(day,stamp)==ok
    assert not allowed(day,stamp,"block22")


def test_actual_365_366_and_pause():
    assert borrow(D(36500),D(14),"2022-02-25","2022-03-24")==D(378)
    assert borrow(D(36600),D(14),"2024-02-28","2024-03-01")==28
    assert borrow(D(100000),D(14),"2024-01-01","2024-01-01")==0
    with pytest.raises(ValueError):
        borrow(D(100),D(14),"2024-01-02","2024-01-01")


def test_bcs_sides():
    assert total(D(100),10,10,"investor",True)==(D(1000),D(0))
    assert total(D(100),10,10,"investor",False)==(D(997),D(3))
    assert total(D(100),10,10,"trader",False)==(D("999.4"),D(".6"))
    with pytest.raises(ValueError):
        total(D(100),17,10,"trader",True)


def quote():
    return Bar(issuer="SBER",sector="BANK",group="BANK",lot=10,tick=".01",open=100,
               high=100,low=100,close=100,floor=".01",ceiling=500,available=100000)


def test_reserve_first_ceiling_before_second_order():
    q=quote()
    args=dict(q=q,side=-1,model="channel",stop=D(104),tariff="trader",book={},nav=D(100000),
              available=D(10000),spent=D(0),share=D(1),level=2,sizing="capacity")
    assert limits(**args,reserved=D(199000))["qty"]==0
    assert limits(**args,reserved=D(198990))["qty"]==10


def fixture(tariff="investor",lev=1):
    venue=SimpleNamespace(actions=lambda *a:{},rows={"SBER":{}})
    tape=SimpleNamespace(rows=lambda s,d:venue.bars)
    a=Account(venue,tape,Case("2022","pair",tariff,"short",lev))
    return a,venue


def holding():
    return Holding("SBER",-1,"channel","SBER/2022-02-20",D(104),D(100),10,D(".01"),"BANK",40,D(3988))


def test_buyback_allowed_on_first_minute_after_gap_and_carry():
    a,v=fixture("trader")
    a.book["SBER"]=holding()
    v.rows["SBER"]["2022-03-24"]=dict(high=115)
    v.bars=[("10:00",110,112,109,10000),("10:02",112,114,110,100)]
    a.execute("2022-03-24","SBER",None)
    assert a.book["SBER"].quantity==30 and a.exit["SBER"]=="Защита"
    assert a.events[-1]["price"]==D("112.02") and a.events[-1]["time"]=="10:02"
    v.bars=[("10:00",115,120,110,1000)]
    a.execute("2022-03-25","SBER",None)
    assert not a.book and a.monthly==299 and not a.exit
    assert a.realized<0 and a.long_cash==100000


def test_locked_proceeds_and_rights_on_previous_balance():
    a,v=fixture()
    a.book["SBER"]=holding()
    a.last="2022-02-25"
    s=Session(opens="2022-03-24T10:00",closes="2022-03-24T13:40",settles=date(2022,3,28),
              bars={"SBER":quote()},dividends={"SBER_2":Dividend(symbol="SBER",per_share=10)})
    a.mark_open("2022-03-24",s)
    assert a.long_cash==100000 and a.debit==400 and a.dividends==0
    assert a.carry==D("41.42")
    assert a.values()[0]==D("99546.58")


def test_orders_expire_and_cannot_create_two_sides():
    a,v=fixture()
    a.pending["SBER"]=(-1,"channel","2022-02-25",D(110))
    a.expire("2022-03-24")
    assert not a.pending
    a.long=a.short={"2022-03-24":{"SBER":dict(action="buy",owner="average",exits=[])}}
    a.decide("2022-03-24",{"SBER":D(100)})
    assert a.pending["SBER"][0]==1


def test_no_short_after_signal_stop_gap_or_at_impossible_price():
    a,v=fixture()
    s=SimpleNamespace(bars={"SBER":quote()})
    a.pending["SBER"]=(-1,"channel","2022-06-01",D(99))
    assert not a.plan("2022-06-02",s,False)
    assert a.events[-1]["reason"]=="За защитой"
    a.pending["SBER"]=(-1,"channel","2022-06-01",D(104))
    req=a.plan("2022-06-02",s,False)
    v.bars=[("10:01",98,100,97,10000),("10:02",100,100,100,10000)]
    a.execute("2022-06-02","SBER",req["SBER"])
    assert not a.book


def test_true_inverse_breakout_and_causality():
    rows=[dict(date=str(i),open=x,high=x+1,low=x-1,close=x)
          for i,x in enumerate([100]*21+[96,97,104,103])]
    history=bearish(rows)
    assert history["channel"]["21"]=="enter"
    assert history["channel"]["23"]=="exit"
    assert bearish(rows[:23])["channel"]["21"]==history["channel"]["21"]
    ranks=[dict(day="a",eligible=list("ABCD"),scores=dict(A=4,B=0,C=0,D=2))]
    assert set(losers(ranks))=={(m,"a") for m in "BCD"}


def test_recall_is_not_a_ban_on_covering():
    from research.short_recall import Recalled,Shock
    _,v=fixture()
    v.bars=[("10:00",93,94,92,1000)]
    a=Recalled(v,SimpleNamespace(rows=lambda *args:v.bars),Shock("2022","pair","investor","short",case="recall"))
    a.last="2022-02-25"
    a.book["SBER"]=holding()
    row=a.tick("2022-03-24",{"SBER":D(93)},SimpleNamespace(main=True,bars={"SBER":quote()},dividends={}))
    assert not row["shares"] and row["carry"]==D("41.42")
    assert row["events"][-1]["reason"]=="Отзыв" and row["events"][-1]["price"]==D("93.02")
    assert row["equity"]==D(100000)+row["short_net"]


@pytest.mark.parametrize("wait",[20,60])
def test_restart_requires_flat_sessions_and_new_signal(wait):
    from research.short_restart import PausedAccount,Resume
    _,v=fixture()
    a=PausedAccount(v,None,Resume("all","pair","investor","short",case="wait"+str(wait)))
    a.long_cash=D(89000)
    session=SimpleNamespace(main=True,bars={},dividends={})
    for i in range(wait-1):
        day=str(date.fromordinal(date(2023,1,1).toordinal()+i))
        assert a.tick(day,{},session)["paused"]
    assert a.guard.resumes==0
    a.tick("2023-04-01",{},SimpleNamespace(main=False,dividends={}))
    assert a.guard.factor==0
    a.short={"2023-04-02":{"SBER":dict(action="buy",owner="channel",exits=[])}}
    a.tick("2023-04-02",{"SBER":D(100)},session)
    assert a.guard.factor==D(".5") and a.guard.resumes==1
    assert a.pending["SBER"][2]=="2023-04-02"
    a.long_cash=D(79000)
    assert a.tick("2023-04-03",{},SimpleNamespace(main=True,bars={"SBER":quote()},dividends={}))["paused"]
    assert a.guard.status=="halt" and not a.book


@pytest.mark.parametrize("size",["rules","capacity"])
def test_reduced_risk_or_reduced_third(size):
    params=dict(q=quote(),side=-1,model="channel",stop=D(109),tariff="investor",book={},nav=D(100000),
                available=D(100000),spent=D(30000),share=D(1),level=2,sizing=size)
    full=limits(**params)
    reduced=limits(**params,factor=D(".5"))
    assert 0<reduced["qty"]<=full["qty"]/2


def test_missing_or_corrupt_report_fails_closed(tmp_path,monkeypatch):
    from web.routers import shorts
    app=FastAPI()
    app.include_router(shorts.router)
    monkeypatch.setattr(shorts,"HOME",tmp_path)
    client=TestClient(app)
    assert client.get("/shorts").status_code==404
    assert client.get("/shorts/files/secret.csv").status_code==404
    (tmp_path/"published").write_text("../",encoding="ascii")
    assert client.get("/shorts").status_code==503
    assert client.get("/shorts/files/shorts.csv").status_code==503


def test_tail_is_only_continuous_empty_pause():
    from research.short_publish import tail
    days=[{"day":str(n),"paused":True,"shares":{}} for n in range(5)]
    days[1]["shares"]={"SBER":-10}
    assert tail(days)=="2"
    days[-1]["paused"]=False
    assert tail(days) is None
