"""H7. Очередь и модель оплаты отделены от цены будущего часа."""
from dataclasses import replace
from decimal import Decimal as D

import pytest

from backtesting.selection import account, queue, fill, receive, Simulation
from market_data.snapshots import encode, digest
from research import selection_forward as paper
from research.selection_report import pick
from tests.test_management import case, day, end, DAYS, INDEX
from trend_models.selection import Plan, Reversal, eligible, exit_rule, score, state, history


def proposal(symbol="A",side=1,sector="metal",rs=.02):
    c = case(side,symbol=symbol)
    c.update(sector=sector,previous=20000)
    c["x"].update(rs=rs,turnover=18.,bull=0,bear=0,crisis=0,gaps=0.,market20=0.)
    c["scores"] = score(c["x"],c["owner"],{})
    return c


def test_training_cutoff_complete_horizon_only_and_shrinkage():
    row = dict(end="2025-12-31",owner="channel",state="flat",side=1,r=70)
    prior = history([row,dict(row,end="2026-01-01",r=-20)],2026)
    assert prior=={("channel",1,"flat"):(1,3/21)}
    c = proposal()
    a = score(c["x"],"channel",prior)
    assert a["n"]==1 and a["estimate"]==pytest.approx(3/21)
    c.update(px=500,fee=900,end="2099-01-01",quantity=123)
    assert score(c["x"],"channel",prior)==a


def test_stress_precedes_direction_and_filter_respects_small_groups():
    c = proposal()
    c["x"].update(crisis=1,bear=1,market20=-.15)
    assert state(c["x"])=="stress"
    c["scores"].update(n=19,estimate=-.5,state="stress")
    assert not eligible(c,Plan(gate="market"))
    assert eligible(c,Plan(gate="history"))
    c["scores"].update(n=20,estimate=-.1)
    assert not eligible(c,Plan(gate="history"))
    c.update(owner="pa_turn")
    assert not eligible(c,Plan(gate="market"))
    c["scores"].update(state="fall")
    assert eligible(c,Plan(gate="market"))


def test_same_issuer_even_across_two_symbols_and_sector_reservation():
    a,b,c,d = proposal(),proposal("B"),proposal("C"),proposal("D",sector="energy")
    b["issuer"] = "A"
    picks = queue([b,d,c,a],Plan(sector=1),{},100000,100000,dict.fromkeys("ABCD",100))
    assert [k[3] for k in picks]==["Заявка","Эмитент занят","Лимит отрасли","Заявка"]
    assert pick("ABCD",2,{"A":a,"B":b,"C":c,"D":d})==["A","C"]


@pytest.mark.parametrize("side",[1,-1])
def test_band_lot_and_past_turnover(side):
    a = proposal(side=side)
    a["previous"] = 590
    _,op,n,_ = queue([a],Plan(),{},100000,100000,{"A":100})[0]
    assert n==50
    assert fill(a,op,n,("11:00",110,112,100,2000),"investor") is None
    assert fill(a,op,n,("11:00",98,101,94,2000),"investor") is None
    assert fill(a,op,n,("11:00",100,102,98,210),"investor")["quantity"]==20
    assert fill(a,D(100),n,None,"investor") is None


def test_no_backfill_when_preferred_is_not_filled_or_future_hour_changes():
    cases = [proposal(),proposal("B",rs=.07)]
    dates = DAYS[:2]
    def run(volume):
        streams = {s:{dates[-1]:day(1)} for s in "AB"}
        streams["B"][dates[-1]]["bars"][1] = ("11:00",100,101,99,volume)
        sim = Simulation(dates,streams,INDEX,ongoing=True)
        return account(sim,cases,dates,Plan("quality",slots=1))
    fail,ok = run(0),run(20000)
    assert fail["accepted"]==0 and ok["accepted"]==1
    assert all([row["action"] for row in q["decisions"]][1]=="Все места заняты" for q in (fail,ok))
    assert [[(t["id"],t["rank"],t["requested"]) for t in q["decisions"]] for q in (fail,ok)][0]==[
        ("B/"+dates[0],1,190),("A/"+dates[0],2,0)]
    assert fail["decisions"][0]["requested"]==ok["decisions"][0]["requested"]


def test_maturity_between_sessions_is_available_once():
    due = {"2022-02-28":18831.99,"2022-03-01":300,"2022-03-28":50}
    assert receive(due,"2022-02-25")==0
    assert receive(due,"2022-03-24")==18831.99+300
    assert receive(due,"2022-03-24")==0
    assert due=={"2022-03-28":50}


@pytest.mark.parametrize("side",[1,-1])
def test_close_waits_resets_and_reacts_to_structure(side):
    c = proposal(side=side)
    rule = Reversal(c,"wait",INDEX)
    a = end(side,100+side*5,-side*.04,10)
    assert not rule.close(a).exit
    assert not rule.close(replace(a,close=100+side*9,date=DAYS[2])).exit
    assert not rule.close(replace(a,date=DAYS[3])).exit
    assert rule.close(replace(a,date=DAYS[4])).exit
    assert Reversal(c,"fast",INDEX).close(a).exit
    assert Reversal(c,"wait",INDEX).close(replace(a,trend=-side)).exit
    assert not Reversal(c,"fast",INDEX).close(replace(a,best=3.99,close=100)).exit
    assert exit_rule("sides",side)==("wait" if side==1 else "even")
    assert exit_rule("inverse",side)==("even" if side==1 else "regime")


def test_delayed_exit_at_next_available_hour_only():
    c = proposal()
    one,two = day(1,False),day(2,False)
    one.update(close=102)
    one["bars"] = one["bars"][:3]
    stream = {"A":{DAYS[1]:one,DAYS[2]:two}}
    sim = Simulation(DAYS[:3],stream,INDEX,ongoing=True)
    a = sim.trade(c,"fast","investor")
    assert a["exit"]==DAYS[2]+" 10:00" and a["events"][0]["day"]==DAYS[1]
    assert sim.trade(c,"wait","investor")["events"][0]["action"]=="Ждать"


@pytest.mark.parametrize("side",[-1,1])
def test_paper_no_backdating_and_open_trade(side):
    c = proposal(side=side)
    days = DAYS[:2]
    stream = day(1,False)
    stream["bars"] = stream["bars"][:2]
    a = paper.advance(days,{"A":{days[-1]:stream}},{},INDEX)
    assert all(x["accepted"]==0 for x in a.values())
    b = paper.advance(days,{"A":{days[-1]:stream}},{days[0]:[c]},INDEX)
    assert len(b)==7 and all(q["positions"][0]["side"]==side for q in b.values())
    expired = paper.advance([days[0],DAYS[4]],{},{days[0]:[c]},INDEX)
    assert all(v["expired"]==[c["id"]] for v in expired.values())


def test_modified_journal_detected(tmp_path,monkeypatch):
    assert not paper.status(tmp_path)["enabled"]
    h = dict(m5="p",symbols=["A"])
    monkeypatch.setattr(paper.h6,"journal",lambda:(h,[]))
    plan = dict(version=1,protocol=paper.PROTOCOL,models=list(paper.MODELS),training=digest([]),
                source=digest(h),m5="p",symbols=["A"],rules=paper.rules(),capital=100000,tariff="investor")
    (tmp_path/"active.json").write_bytes(encode(dict(plan=plan,proof=digest(plan))))
    (tmp_path/"history.json").write_bytes(encode([]))
    assert paper.journal(tmp_path)[1]==[]
    (tmp_path/"history.json").write_bytes(encode([1]))
    with pytest.raises(ValueError):
        paper.journal(tmp_path)


def test_release_and_file_validation(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import selection
    monkeypatch.setattr(selection,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as error:
        selection.page()
    assert error.value.status_code==404
    monkeypatch.setattr(selection,"edition",lambda:({"files":{"queue.csv":"x"}},"id"))
    for file,version,code in (("other","id",404),("queue.csv","bad",409),("queue.csv","id",503)):
        with pytest.raises(HTTPException) as error:
            selection.download(file,version)
        assert error.value.status_code==code


@pytest.mark.parametrize("side,entry,sl",[(1,324.,311.04),(-1,252.92,263.04),(1,304.22,292.05)])
def test_initial_protection_is_from_execution_price(side,entry,sl):
    from research.selection_publish import verify_stop
    row = dict(id="SBER",price=entry,sl=sl,side=side)
    verify_stop(row,.01)
    with pytest.raises(ValueError):
        verify_stop(dict(row,sl=sl+.01),.01)


@pytest.mark.parametrize("side",[-1,1])
def test_initial_stop_touched_in_entry_hour_and_filled_after(side):
    from backtesting.selection import position
    c = proposal(side=side)
    bar = day(1,False)
    bar["bars"][1] = ("11:00",100,107,93,10000)
    bar["bars"][2] = ("12:00",100-side*6,110,90,10000)
    sim = Simulation(DAYS[:2],{"A":{DAYS[1]:bar}},INDEX)
    from backtesting.adaptive_exit import prepare_path
    path = prepare_path(c,sim.days,sim.streams["A"])
    for method in ("even","regime","wait","sides"):
        t = position(c,path,method,INDEX)
        assert t["sl"]==100-4*side and t["last"]==t["sl"]
        assert t["reason"]=="SL" and t["exit"]==DAYS[1]+" 12:00"
        assert t["r"]<-1
