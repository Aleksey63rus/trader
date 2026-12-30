"""H6. Срез информации, журнал, порядок исполнения, счёт и повторное вложение."""
from dataclasses import replace
from datetime import datetime

import pytest

from backtesting.adaptive_exit import PositionClose, PositionHour
from backtesting.management import account, simulate, sized
from research import management_forward as paper
from research.management_report import progression
from trend_models.management import Management, distance, state

DAYS = ["2026-02-"+str(n) for n in (10,11,12,13,16,17,18,19)]
INDEX = {day:100 for day in DAYS}


def case(side=1,k=1,symbol="TEST"):
    return dict(id=symbol+"/"+DAYS[k-1],day=DAYS[k-1],symbol=symbol,issuer=symbol,
        side=side,levels=dict(close=100,atr=2,local=97,edge=95,pivot=94,wall=93,boundary=91),
        x=dict(trend=0,rs=.01,impulse=.3,side=side,hv=.02,rv=.02,squeeze=.9),quantity=100,
        start=DAYS[k],px=100.,lot=10,tick=.01,fee=0.,owner="channel")


def bar(stamp="12:00",side=1,best=2.,pivots=()):
    return PositionHour(DAYS[1]+" "+stamp,1,side,100.,4.,100-side*4,best,0.,pivots)


def end(side=1,price=101,market=0,best=2.,d=1):
    return PositionClose(DAYS[d],d,side,100,100.,4.,100-side*4,best,0.,price,2.,0,market,.01)


def day(k,stop=True):
    return dict(date=DAYS[k],prior=100,close=100,trend=0,member=True,factor=1,rights=0,
        atr=2.,market=0.,high=106,low=94,cover=17,exits=[],pivots=[],borrow=.0004,
        bars=[("10:00",100,101,99,20000),("11:00",100,101,99,20000),
              ("12:00",100,106,94 if stop else 100,20000),("13:00",100,101,99,20000)])


@pytest.mark.parametrize("side",[1,-1])
def test_levels_simultaneous_crossing_and_mirror(side):
    rule=Management(case(side),"switch",INDEX)
    sl=rule.hour(bar(side=side,best=12))
    assert sl==pytest.approx(100+side*8.4)
    assert [v["gate"] for v in rule.crossings]==[.5,1,2,3]
    assert len(rule.events)==1 and rule.events[0]["stage"]==3
    assert rule.hour(replace(bar(side=side,best=12),stop=sl)) is None
    assert distance(1,"fade",1)==.7 and distance(.5,"fade",.9)==-.25


def test_tiers_and_dropping_one_tier():
    for name,tier in (("skip05",0),("skip1",.5),("skip2",1.),("skip3",2.)):
        rule=Management(case(),name,INDEX)
        gate={"skip05":2,"skip1":4,"skip2":8,"skip3":12}[name]
        rule.hour(bar(best=gate))
        assert rule.stage==tier
    assert state(2,2,1,.03,1.8,2,0)=="trend"
    assert state(1,4,0,0,.7,1,0)=="wait"
    assert state(1,2,-1,0,.4,1,0)=="fade"
    assert state(1,2,0,0,.9,1,0)=="impulse"


def test_before_and_after_close_are_separate():
    rule=Management(case(),"even",INDEX)
    rule.hour(bar(best=2.1))
    assert rule.crossings[0]["state"]=="impulse"
    change=rule.close(end(price=100.2,best=2.1))
    assert change.stop is None and not change.exit
    rule.hour(replace(bar(best=4.2),sessions=2,stamp=DAYS[2]+" 10:00"))
    assert rule.crossings[-1]["state"]=="fade"


@pytest.mark.parametrize("side",[1,-1])
def test_market_exit_requires_both_relative_weakness_and_bad_market(side):
    c=case(side)
    rule=Management(c,"guard",INDEX)
    assert not rule.close(end(side,100+side*2,-.05*side)).exit
    assert not rule.close(end(side,100-side*2,-.02*side)).exit
    assert rule.close(end(side,100-side*2,-.05*side)).exit
    assert rule.events[0]["action"]=="удержание по силе"


def test_new_fractal_available_only_after_activation():
    c=case()
    c["x"].update(impulse=1,trend=1)
    rule=Management(c,"switch",INDEX)
    sl=rule.hour(bar(best=6,pivots=((DAYS[1]+" 12:00",103.),)))
    assert sl==100.
    late=bar("13:00",best=6,pivots=((DAYS[1]+" 14:00",104.),))
    assert rule.hour(replace(late,stop=100)) is None
    assert rule.hour(replace(late,stamp=DAYS[1]+" 14:00",stop=100))==104.


def test_future_changes_never_affect_hour_and_trigger_has_latency():
    from backtesting.adaptive_exit import prepare_path
    c=case()
    seq={DAYS[1]:day(1,False),DAYS[2]:day(2)}
    x=simulate(c,prepare_path(c,DAYS,seq)[:2],"combo",INDEX,detail=True)
    other={**INDEX,DAYS[2]:50}
    y=simulate(c,prepare_path(c,DAYS,seq)[:2],"combo",other,detail=True)
    assert x["events"]==y["events"]
    assert x["exit"]==DAYS[2]+" 10:00" and x["reason"]=="SL"
    assert x["protection"][1][0]==DAYS[1]+" 13:00"
    seq[DAYS[1]]=day(1)
    z=simulate(c,prepare_path(c,DAYS,seq)[:2],"combo",INDEX,detail=True)
    assert z["exit"]==DAYS[1]+" 13:00" and not z["events"]


def test_target_already_crossed_in_same_hour_excluded():
    v=dict(outcomes=dict(even=dict(mfe=2.5,r=1.,crossings=[
        dict(gate=.5,best=2.,state="trend"),dict(gate=2,best=2.,state="trend")])))
    groups=progression([v])
    assert sum(g["n"] for g in groups)==1
    assert next(g for g in groups if g["n"])["gate"]==2.


def test_capital_released_only_at_settlement_and_issuer_reserved():
    group = [case(k=1,symbol=x) for x in "ABCDE"]
    group[1]["issuer"]="A"
    group.append(case(k=2,symbol="D"))
    streams={c["symbol"]:{d:day(i) for i,d in enumerate(DAYS)} for c in group}
    volumes={c["id"]:100000 for c in group}
    run=account(group,DAYS,streams,INDEX,volumes,"combo",keep=True)
    assert run["accepted"]==4 and run["closed"]==4 and run["rejected"]==2
    assert {q["action"] for q in run["decisions"]}=={"Все места заняты","Эмитент занят","Вход"}
    assert run["ledger"][1]["received"]==0 and run["ledger"][1]["due"]>50000
    assert run["ledger"][1]["due"]==run["ledger"][2]["received"]
    assert run["ledger"][-1]["cash"]==run["nav"]
    assert sum(t["net"] for t in run["trades"])+100000==pytest.approx(run["nav"],abs=.01)
    assert account(group,DAYS,streams,INDEX,volumes,"combo","trader")["monthly"]==299


def test_size_respects_prior_volume_and_price_band():
    c=case()
    data={c["start"]:day(1)}
    assert sized(c,data,130,100000,100000,"investor")[0]["quantity"]==10
    assert sized(c,data,99,100000,100000,"investor")[0] is None
    data[c["start"]]["bars"][1]=("11:00",110,112,109,10000)
    assert sized(c,data,50000,100000,100000,"investor")[0] is None


@pytest.mark.parametrize("side",[1,-1])
def test_forward_must_have_timely_signal_and_keeps_open_position(side):
    c=case(side)
    c["previous"]=50000
    d=day(1)
    d["bars"]=d["bars"][:2]
    stream={c["symbol"]:{DAYS[1]:d}}
    args=(DAYS[:2],stream,{DAYS[0]:[c]},INDEX)
    empty=paper.advance(*args,set())
    assert all(q["accepted"]==0 for q in empty.values())
    seen=paper.advance(*args,{DAYS[0]})
    assert all(q["accepted"]==1 and q["closed"]==0 for q in seen.values())
    assert all(q["positions"][0]["side"]==side for q in seen.values())


def test_journal_refuses_forged_activation_and_late_cutoff(tmp_path):
    from research.fractal_paper import classify
    plan=dict(after="2026-12-29",created="2026-12-30T10:00")
    r=dict(day="2026-12-30",main=True,status="timely",stamp="2026-12-31T03:00")
    assert classify(plan,r,datetime(2026,12,31,8,59))=="timely"
    assert classify(plan,r,datetime(2026,12,31,9,0))=="late"
    assert not paper.status(tmp_path)["enabled"]
    (tmp_path/"active.json").write_text('{"plan":{},"proof":"broken"}')
    with pytest.raises(ValueError):
        paper.status(tmp_path)


def test_download_rejects_unknown_stale_and_tampered(monkeypatch,tmp_path):
    from fastapi import HTTPException
    from web.routers import management
    monkeypatch.setattr(management,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        management.page()
    assert err.value.status_code==404
    monkeypatch.setattr(management,"edition",lambda:({"files":{"signals.csv":"x"}},"id"))
    for name,key,code in (("abc","id",404),("signals.csv","bad",409),("signals.csv","id",503)):
        with pytest.raises(HTTPException) as exc:
            management.download(name,key)
        assert exc.value.status_code==code
