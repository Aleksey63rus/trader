"""Минимальные воспроизводимые истории М5. Сетевые запросы не требуются."""
from datetime import date,datetime
from decimal import Decimal as D
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backtesting.continuity import Replay, credit, continuous, slice_order
from backtesting.portfolio import Account, Session
from market_data import m5_iss
from market_data.continuity import broker_days, settlements, split_check
from research.continuous_plan import DATES,Trial,grid,register,ledger
from risk.recovery import Recovery
from risk.sizing import Policy,Position
from web.app import app
from web.routers import continuity


def test_offline_replay_never_initializes_a_network_session(tmp_path,monkeypatch):
    monkeypatch.setattr(m5_iss, "verified_session", lambda _: pytest.fail("Сетевой сеанс"))
    for folder in (tmp_path,None):
        with pytest.raises(FileNotFoundError):
            m5_iss.Archive(folder,offline=True).get("absent")


def test_alor_candles_are_not_synthesized():
    def candle(d):
        return dict(time=int(datetime.fromisoformat(d+"T00:00:00+00:00").timestamp()),
                    open=90,low=80,high=100,close=95,volume=50)
    seq=[candle(d) for d in ("2022-02-25","2022-03-24")]
    assert list(broker_days(seq))==["2022-02-25","2022-03-24"]
    with pytest.raises(ValueError):
        broker_days([*seq,seq[1]])
    with pytest.raises(ValueError):
        broker_days([dict(seq[0],volume=0)])


@pytest.mark.parametrize("code",["SBER","RU0009029540"])
def test_split_requires_explicit_recalculation(code):
    table={"columns":["tradedate","secid","before","after"],"data":[["2022-03-24",code,1,10]]}
    with pytest.raises(ValueError,match="пересчёт количества"):
        split_check(table)
    with pytest.raises(ValueError,match="сверка списка"):
        split_check(dict(table,data=[]))


def test_halt_does_not_reset_known_sessions_or_invent_a_price():
    rows=[dict(date=d,primary=False,valid=False,reset=True,turnover=None,segment=1) for d in ("2022-03-09",)]
    continuous(rows)
    assert rows[0]["segment"]==0
    with pytest.raises(ValueError):
        continuous([dict(rows[0],valid=True)])
    with pytest.raises(ValueError):
        continuous([dict(rows[0],date="2021-03-09")])
    days=settlements(["2022-02-24","2022-02-25","2022-03-24","2022-03-25"])
    assert days["2022-02-24"]=="2022-02-28" and days["2022-02-25"]=="2022-03-01"


@pytest.mark.parametrize("wait",[20,60])
def test_wait_for_complete_sessions_and_retained_peak(wait):
    g=Recovery(wait,D(100000))
    assert g.observe(D(90000),False)=="pause"
    for _ in range(wait):
        g.observe(D(90000),False,count=True)
        g.observe(D(90000),True,count=False)
    assert g.elapsed==0
    for _ in range(wait-1):
        assert g.observe(D(90000),True,count=True)=="pause"
    assert g.observe(D(90000),True,count=True)=="reduced"
    assert g.factor==D(".5") and g.peak==100000
    assert g.observe(D(85500),True)=="pause"
    assert g.observe(D(80000),True)=="halt"
    assert g.observe(D(101000),True,count=True)=="halt"


def test_recovery_needs_previous_maximum():
    guard=Recovery(1,D(100))
    guard.observe(D(88),True)
    guard.observe(D(88),True,count=True)
    assert guard.factor==D(".5")
    guard.observe(D(99),False)
    assert guard.factor==D(".5")
    guard.observe(D(100),False)
    assert guard.factor==1 and guard.resumes==1


def test_no_reset_policy_is_still_available():
    g=Recovery(None,D(100000))
    for i in range(300):
        g.observe(D(88000),True,count=True)
    assert g.factor==0 and g.resumes==0
    assert g.observe(D(92000),False)=="normal"


@pytest.mark.parametrize("vol,cap,expected",[(85,10,0),(100,10,10),(301,10,30),(5000,1,50),(100000,1,60)])
def test_only_whole_lots_with_volume(vol,cap,expected):
    fill=slice_order(("10:01",100,101,99,vol),60,10,D(".01"),Policy(participation_pct=cap),True,D(101))
    assert (fill["quantity"] if fill else 0)==expected
    if expected:
        assert fill["remaining"]==60-expected and fill["price"]==D("100.02")


def test_cannot_cross_limit_or_minute_range():
    args=(50,10,D(".01"),Policy(),True)
    assert slice_order(("10:01",100,101,99,2000),*args,D("100.01")) is None
    assert slice_order(("10:02",100,100,99,2000),*args,D("100.08")) is None


def test_held_stock_protected_after_suspension_and_partial_exit():
    source=SimpleNamespace(lows=lambda s,d,am=False:[] if am else [("10:00",900000,880000,1000)])
    bars={"2022-03-24":[("10:00",90,91,88,1000),("10:01",89,90,87,100)],
          "2022-03-25":[("10:00",85,90,84,1000)]}
    source.settled={"2022-03-24":"2022-03-28","2022-03-25":"2022-03-29"}
    tape=SimpleNamespace(rows=lambda s,d:bars[d])
    sim=Replay(source,tape,Trial("2022","mean","volume"))
    sim.book.positions["SBER"]=Position(issuer="SBER",sector="BANK",group="BANK",lot=10,tick=".01",
            shares=40,cost=4000,mark=100,marked="2022-02-25",stop=96,source="SBER/2022-02-20")
    sim.owners["SBER"]="mean"
    sim.log=[]
    sim.execute("2022-03-24","SBER",None)
    assert sim.book.positions["SBER"].shares==30 and sim.pending["SBER"][1]=="Защита"
    assert sim.log[0]["time"]=="10:01" and sim.log[0]["price"]==D("88.98")
    sim.execute("2022-03-25","SBER",None)
    assert not sim.book.positions and not sim.pending and len(sim.book.sales)==2


def test_payment_needs_evidence_and_preserves_equity():
    a=Account(peak=100,cash=100,rights={"a":D(52),"b":D(48)})
    when=datetime(2022,12,29,15)
    for amount,day,doc in [(53,when,"proof"),(52,when,""),(52,datetime(2022,12,28),"proof")]:
        with pytest.raises(ValueError):
            credit(a,"a",D(amount),when,day,doc)
    credit(a,"a",D(52),when,when,"receipt")
    assert a.cash==152 and a.cash+a.due()==200 and a.rights=={"b":48}
    with pytest.raises(ValueError):
        credit(a,"a",D(52),when,when,"receipt")


def test_receipts_are_available_only_after_confirmation():
    t=Trial("2022","average","volume")
    proof=dict(reference="GAZP_22",amount=D(45),when=datetime(2022,10,20,11),document="sample")
    sim=Replay(None,None,t,receipts=[proof])
    sim.book.rights["GAZP_22"]=D(45)
    sim.log=[]
    for day,expected in [("2022-10-20",100000),("2022-10-21",100045)]:
        session=Session(opens=day+"T10:00",closes=day+"T18:40",settles=date(2022,10,24))
        sim.account_open(day,session)
        assert sim.book.cash==expected


def test_continuity_registration_includes_2022(tmp_path):
    db=tmp_path/"experiments.sqlite"
    first=register("check",tmp_path,db)
    assert first==register("check",tmp_path,db)
    assert ledger.audit(db)["events"]==3
    assert all(a<="2022-01-01" and b>="2022-12-31" for a,b in DATES.values())
    assert len({t.key for p in DATES for t in grid(p)})==165


def test_missing_continuity_report(tmp_path,monkeypatch):
    monkeypatch.setattr(continuity,"HOME",tmp_path)
    c=TestClient(app)
    assert c.get("/continuity").status_code==404
    assert c.get("/continuity/files/unknown.sqlite").status_code==404
    (tmp_path/"published").write_text("../bad")
    assert c.get("/continuity/files/summary.csv").status_code==503
