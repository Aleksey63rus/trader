"""H2. Границы свечей, порядок операций и независимое наблюдение."""
from datetime import datetime
from decimal import Decimal as D
from types import SimpleNamespace
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backtesting.exit_rules import permit, Tracker, Managed
from backtesting.pa_moex import Test as Case
from market_data.snapshots import digest,encode
from research import exit_study as run,exit_data as wide,exit_forward as live
from research.exit_fixed import stop_at_one
from research.exit_moves import Minutes,dist,proportion,summary
from research.exit_scale import price
from web.routers import exits


@pytest.mark.parametrize("side,begin,end,low,high,move",[
    (1,70,75,66,100,5),(-1,100,95,70,104,5),(1,70,66,66,100,-4),(-1,100,104,70,104,-4)])
def test_mfe_including_reversals(side,begin,end,low,high,move):
    change,peak,adverse=dist(side,begin,end,low,high)
    assert (change,peak,adverse)==(move,30,4)
    assert proportion(change,peak)==(16.6667 if change>0 else -13.3333)
    assert proportion(change,0) is None


class Feed:
    def __init__(self,rows):
        self.series=rows

    def rows(self,s,d):
        return self.series


def test_fifo_gaps_and_partial_exit():
    tape=Feed([("10:00",68,999,1,100),("10:01",70,105,68,100),
               ("10:02",73,80,68,100),("10:03",75,76,68,100),
               ("10:04",90,100,69,100),("10:05",71,120,1,100),("10:06",90,200,30,100)])
    day="2021-01-11"
    events=[(day+" "+t,dict(kind=kind,price=p,quantity=q,reason=why,stop=66))
        for t,kind,p,q,why in [("10:01","entry",70,10,"Вход"),("10:03","exit",75,5,"Часть"),
                               ("10:05","exit",71,5,"Сигнал")]]
    row=dict(key="example",source="X/Y",symbol="X",side=1,qty=10,remaining=0,model="x",
             entry=events[0][0],last_fill=events[-1][0],pnl=29,fees=1,borrow=0,dividend=0,reason="Сигнал")
    item=Minutes(tape,[day]).measure(row,events)
    assert item["best"]==100 and item["exit"]==73 and item["partial"]
    assert (item["mfe"],item["move"],item["mae"],item["capture"])==(20,3,2,15)
    assert item["upper"]==42.5 and item["back"]==17
    assert summary([item])["gross"]==30
    assert Minutes(tape,[day]).measure(dict(row,remaining=1),events) is None


@pytest.mark.parametrize("side",[1,-1])
@pytest.mark.parametrize("rule",["even","half","part"])
def test_stop_is_armed_once_and_partial_respects_lot(side,rule):
    p=SimpleNamespace(stop=D(100-4*side),side=side,tick=D(".01"),lot=10,quantity=50)
    t=Tracker()
    t.add(p,{"price":D(100),"quantity":50})
    assert not t.advance(p,rule,("",100,101,99,100),None)
    assert t.advance(p,rule,("",100,104,96,100),None)
    assert p.stop==100 and t.partial==(20 if rule=="part" else 0)
    assert not t.advance(p,rule,("",100,109,90,100),None)


def simulate(ticks,rule="even"):
    acc=object.__new__(Managed)
    acc.v=SimpleNamespace(atr={},number={},two={})
    acc.t=Case("all","investor")
    acc.rule=rule
    p=SimpleNamespace(stop=D(96),side=1,quantity=10,tick=D(".01"),lot=1,model="average",source="X/before")
    track=Tracker()
    track.add(p,dict(price=D(100),quantity=10))
    acc.book={"SBER":p}
    acc.exit={}
    acc.log=[]
    acc.track={"SBER":track}
    acc.tape=Feed(ticks)
    fills=[]
    def sell(day,pos,bar,qty,why):
        pos.quantity-=qty
        fills.append((bar[0],qty,why))
        return qty
    acc.sell=sell
    acc.execute("2026-12-22","SBER",None)
    return acc.log,fills


def test_prior_stop_wins_if_conflict():
    reports,orders=simulate([("10:00",100,105,95,160),("10:01",91,96,90,160)])
    assert not reports and orders==[("10:01",10,"Защита")]


def test_new_stop_touches_from_next_minute_only_and_executes_later():
    ticks=[("10:00",100,104,99,100),("10:01",103,105,99,160),("10:02",91,96,90,160)]
    reports,orders=simulate(ticks)
    assert reports[0]["time"]=="10:00" and reports[0]["stop"]=="100"
    assert orders==[("10:02",10,"Защита")]
    assert simulate(ticks[:1])==(reports,[])


@pytest.mark.parametrize("rule",["trail","atr"])
def test_no_stop_loosening(rule):
    p=SimpleNamespace(stop=D("96"),side=1,tick=D(".01"))
    t=Tracker(best=D(100))
    assert t.advance(p,rule,("",100,110,100,10),D(2))
    prev=p.stop
    assert not t.advance(p,rule,("",100,106,99,10),D(4)) and p.stop==prev


@pytest.mark.parametrize("mode,side,model,allowed",[(None,-1,"channel",True),(1,-1,"pullback",False),
          (-1,-1,"pullback",True),(0,1,"average",False),(0,-1,"pa_turn",True)])
def test_market_switch_does_not_use_future(mode,side,model,allowed):
    assert permit("switch",mode,side,model)==allowed
    assert permit("add",mode,side,model)
    assert not permit("pause",0,side,model)


def test_terms_from_prior_observations_only():
    quotes=[("10:00",20,20.1,19.9,100),("10:01",20.05,20.15,19.95,70)]*20
    terms=wide.infer(quotes)
    assert terms==(10,D(".05")) and wide.compatible(quotes,*terms)
    assert not wide.compatible([("11:00",20,20.01,19.99,100)],*terms)
    assert wide.infer(quotes[:6]) is None
    assert price(329.45000000000005,D("0.0002"))==D("0.06589")
    assert price(85.15,D(100))==8515


def test_fixed_experiment_next_available_minute_and_no_optimistic_fill():
    d="2020-12-14"
    ticks=[("10:02",101,105,99,1000),("10:03",102,104,98,1000),("10:04",97,98,96,1000)]
    x=dict(symbol="SBER",side=1,start=d+" 10:01",end=d+" 10:09",quantity=10,source="SBER/A",exit=96,net=-40)
    entries=[(x["start"],dict(kind="entry",price=100,quantity=10,stop=96)),
             (x["end"],dict(kind="exit",amount=957))]
    result=stop_at_one(Feed(ticks),[d],x,entries,"investor")
    assert result["early"]==d+" 10:04" and result["after"]==96.98
    assert result["delta"]>0


def test_known_time_deadline():
    assert live.eligible("2026-12-29",datetime(2026,12,30,8,59),"2026-12-28")
    assert not live.eligible("2026-12-29",datetime(2026,12,30,9),"2026-12-28")
    assert not live.eligible("2026-12-28",datetime(2026,12,29,1),"2026-12-28")


def test_outcome_fifth_day_and_missing_price():
    items=[dict(main=True,day=str(i),status="timely" if not i else "late",stamp="recorded",
                items={"SBER":dict(bar=[1,2,1,105 if i==5 else 1],open=100,votes={"pa":-1})}) for i in range(6)]
    assert live.outcomes(items[:5])[0]["state"]=="pending"
    assert live.outcomes(items)[0]["movement"]==-5
    items[3]["items"]["SBER"]["bar"]=None
    assert live.outcomes(items)[0]["state"]=="gap"


def test_journal_detects_rewrite(tmp_path):
    cfg={"protocol":run.PROTOCOL,"panel":wide.PANEL_KEY,"version":1}
    (tmp_path/live.ACTIVE).write_bytes(encode(cfg))
    row=dict(day="2026-12-29",plan=digest(cfg),parent=digest(cfg))
    row["proof"]=digest(row)
    path=tmp_path/"2026-12-29.json"
    path.write_bytes(encode(row))
    assert live.journal(tmp_path)[1][0]==row
    path.write_bytes(encode(dict(row,extra=3)))
    with pytest.raises(ValueError):
        live.journal(tmp_path)


def test_registered_experiments_and_api(monkeypatch,tmp_path):
    from research import exit_wide
    assert digest(run.DOC.read_text(encoding="utf8"))==run.PROTOCOL
    assert len(set(t.key for t in run.grid()))==218
    assert len(set(t.key for t in exit_wide.grid()))==32
    app=FastAPI()
    app.include_router(exits.router)
    monkeypatch.setattr(exits,"RELEASE",tmp_path)
    client=TestClient(app)
    assert client.get("/exits").status_code==404
    assert client.get("/exits/files/private.sqlite").status_code==404
    assert client.post("/exits/forward",json={}).status_code==405
