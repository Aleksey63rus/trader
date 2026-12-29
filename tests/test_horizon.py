"""H1. Синтетические котировки, отдельные журналы, без обращения к сети."""
from decimal import Decimal as D
from types import SimpleNamespace as NS

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backtesting.horizon import Account,direction
from market_data.snapshots import digest,encode
from research import horizon as study,horizon_extra,horizon_index
from research import horizon_blind as blind,horizon_data as hd,horizon_study as wide
from research.horizon_frames import timeline
from trend_models import horizon as h
from trend_models.price_action import candles
from web.routers import horizon as api


def series(rows):
    return candles((f"2020-{i:03}",*x) for i,x in enumerate(rows))


def mirror(rows):
    return [(200-o,200-l,200-hi,200-c) for o,hi,l,c in rows]


@pytest.mark.parametrize("side",[1,-1])
def test_vcp_three_blocks_volume_and_causality(side):
    rows=[(100,100+k,100-k,100) for k in [9]*5+[6]*5+[3]*5]+[(102,112,100,110)]
    bars=series(rows if side==1 else mirror(rows))
    vols=[300]*5+[200]*5+[100]*5+[410]
    assert h.vcp(bars,vols,15)==side
    assert not h.vcp(bars,vols[:-1]+[100],15)
    assert not h.vcp(bars,[300]*16,15)
    assert h.vcp(bars+[bars[0]],vols+[999999],15)==side


@pytest.mark.parametrize("side",[1,-1])
def test_avwap_uses_prior_anchor_without_rounding(side):
    rows=[(100,102,98,99)]*16+[(100,102,90,95)]+[(100,102,97,99)]*3+[(99,103,95,101)]
    bars=series(rows if side==1 else mirror(rows))
    volumes=[D(5)]*21
    side_out,detail=h.anchored(bars,volumes,[D(500)]*21,20)
    assert side_out==side and detail==dict(anchor="2020-016",price=100.0)
    assert h.anchored(bars,volumes,[D(500)]*20+[D(0)],20)==(0,None)
    assert h.anchored(bars,volumes,[D(500)]*20+[D(600)],20)==(0,None)


@pytest.mark.parametrize("side",[1,-1])
def test_retest_only_first_return_after_break(side):
    rows=[(100,102,98,100)]*23+[(101,108,101,106),(105,107,104,106),(102,106,101.5,104)]
    orient=lambda r:r if side==1 else mirror(r)
    assert h.retest(series(orient(rows)),25)[0]==side
    rows[24]=(104,107,102,106)
    assert h.retest(series(orient(rows)),25)[0]==0


def test_future_prices_cannot_change_measurement():
    bars=series([(100,103,95,102)]*65+[(100,140,90,130)])
    q=[D(1000000)]*66
    money=[D(100000000)]*66
    assert h.measure(bars,q,money,64)==h.measure(bars[:65],q[:65],money[:65],64)
    assert h.measure(bars,q,money,59) is None
    assert h.measure(bars,q,[1]*66,64) is None


def test_strength_requires_complete_window_and_uses_index():
    prices=[D(100)]*120+[D(120)]
    assert h.strength(prices,[100]*121)==20
    assert h.strength(prices,[100]*120+[120])==0
    assert h.strength(prices,[100]*35+[None]+[100]*85) is None
    assert h.strength(prices[:-1],[100]*121) is None
    assert h.regime([100]*19+[110])==1
    assert h.regime([100]*19+[90])==-1
    assert not h.regime([100]*20)


def test_no_score_tie_break_by_alphabet():
    scores={str(i):i-7 for i in range(15)}
    ranks=h.rank(scores,1)
    assert ranks["14"]["regime"]==1 and ranks["0"]["rank"]==-1 and ranks["0"]["regime"]==0
    scores["11"]=scores["12"]
    assert not h.rank(scores,1)["12"]["rank"]
    del scores["1"]
    assert not any(x["rank"] for x in h.rank(scores,1).values())


@pytest.mark.parametrize("name",h.DETECTORS)
def test_combination_needs_matching_direction_and_zone(name):
    row={name:1,"pa":-1,"zone":1}
    assert h.signal(row,name)==1 and not h.signal(row,name+"_pa")
    row["pa"]=1
    assert h.signal(row,name+"_fib")==1
    row["zone"]=-1
    assert not h.signal(row,name+"_fib")
    assert h.consensus([-1,1,1])==0 and h.consensus([0,-1])==-1


@pytest.mark.parametrize("side",[-1,1])
def test_large_requires_two_full_confirmations(side):
    note=dict(side=side,pa=True,excluded=False,zone=None)
    flags={"8":dict(side=side),"4":dict(side=side)}
    assert direction("chain",note,None,flags)==side
    assert not direction("chain",note,None,{"8":dict(side=side)})
    assert not direction("chain",note,None,dict(flags,**{"4":dict(side=-side)}))
    assert not direction("large",dict(note,excluded=True),None,flags)
    assert direction("small",note,None,{})==side
    assert not direction("add",note,None,flags)


def time_series(day,stamps):
    return pd.DataFrame([[100+i,102+i,99+i,101+i,500] for i in range(len(stamps))],
        columns=["open","high","low","close","volume"],
        index=pd.to_datetime([day+" "+x+":00:00" for x in stamps]))


def test_hourly_prefix_does_not_use_overlapping_bars():
    day="2024-04-12"
    f=time_series(day,["10","11","12","13","14","15","16","17"])
    signal=timeline(f,{day})[day]
    assert signal["1"]==dict(start="10:00",two="12:00",last="12:59",ready="13:00")
    assert "8" in signal and signal["4"]["end"]=="18:00"
    prefix=timeline(f.iloc[:3],{day})[day]
    assert prefix["1"]==signal["1"] and "4" not in prefix and "8" not in prefix
    assert not timeline(f.iloc[:2],{day}).get(day,{}).get("1")
    assert not timeline(f.iloc[[0,1,3]],{day}).get(day,{}).get("1")


def test_shortened_session_and_delayed_open():
    # Торги до 13:40, подтверждение в 13:00 ещё допустимо. В 14:00 уже нет.
    day="2022-03-24"
    early=time_series(day,["10","11","12"])
    assert timeline(early,{day})[day]["1"]["ready"]=="13:00"
    late=time_series(day,["11","12","13"])
    assert "1" not in timeline(late,{day}).get(day,{})
    day="2024-11-07"
    assert "1" not in timeline(time_series(day,["10","11","12","13"]),{day}).get(day,{})


def test_entry_window_for_chain_vs_default():
    day="2024-05-13"
    account=NS(t=NS(version="chain"),v=NS(frames={"S":{day:{"1":{"last":"12:59","ready":"13:00"}}}}))
    order=dict(symbol="S",source="S/2024-05-12",model="pa_turn",side=1)
    valid=lambda x:Account.entry_check(account,day,order,x)
    assert not valid("12:59") and valid("13:00") and valid("13:14") and not valid("13:15")
    order["source"]="S/"+day
    assert not valid("13:00")
    order["model"]="average"
    assert valid("10:01") and not valid("13:00")


def test_membership_uses_previous_month_including_halt(monkeypatch):
    dates=["2017-01-31","2017-02-01","2022-02-25","2022-03-24","2022-03-31","2022-04-01"]
    monkeypatch.setattr(hd,"membership",lambda a,d:d)
    months=hd.monthly(None,dates)
    assert months["2017-02"]=="2017-01-31"
    assert months["2022-03"]=="2022-02-25" and months["2022-04"]=="2022-03-31"


def test_segment_reset_and_calendar_gap_2022():
    days=["2022-02-25","2022-03-24","2022-03-25","2022-03-28","2022-03-29"]
    raw={d:[100,105,95,102,1000,100000] for d in days}
    months={k:{"weights":{"S":1}} for k in ("2022-02","2022-03")}
    del raw[days[3]]
    stats,seg=hd.observe("S",raw,days,months,[100]*5,{days[2]}, {})
    assert seg[days[0]]==seg[days[1]] and seg[days[2]]==days[2] and seg[days[-1]]==days[-1]
    assert stats["missing"]==1 and stats["warmup"]==4


def test_forward_baseline_no_same_day_and_no_fill_missing():
    days=list("abcdef")
    values={x:[100,110,90,105,100,10000] for x in days}
    values["a"][3]=90
    data=dict(dates=days,series={"S":values},segments={"S":dict.fromkeys(days,"a")})
    assert wide.outcome(data,"S",0)==("done",5)
    assert wide.outcome(data,"S",1)==("pending",None)
    data["segments"]["S"]["f"]="f"
    assert wide.outcome(data,"S",0)==("break",None)


def test_pre_registered_design():
    hd.protocol()
    for jobs,n in ((study.grid(),372),(horizon_extra.grid(),46),(horizon_index.grid(),56)):
        keys=[x.key for x in jobs]
        assert len(set(keys))==len(keys)==n


def samples():
    return [dict(id=str(i),history=[[100,103,97,100,1]]*60,
        answer=dict(date="2022-01-11",symbol="SECRET"+str(i),algorithm=-1,until="2022-01-18",
                    move=3.5,future=[[105,106,101,104,1]]*5)) for i in range(2)]


def test_no_disclosure_prior_to_commit_and_no_second_vote(tmp_path):
    db=tmp_path/"answers.sqlite"
    cards=samples()
    key=digest(cards)
    before=blind.state(key,cards,[])
    assert not db.exists() and b"SECRET" not in encode(before) and b"2022" not in encode(before)
    token=before["current"]["token"]
    after=blind.submit(db,key,cards,token,1)
    assert after["person"]==3.5 and after["model"]==-3.5 and after["last"]["symbol"]=="SECRET0"
    assert b"SECRET1" not in encode(after)
    with pytest.raises(blind.Conflict):
        blind.submit(db,key,cards,token,0)
    end=blind.submit(db,key,cards,after["current"]["token"],0)
    assert not end["current"] and end["done"]==2 and end["person"]==1.75
    assert len(blind.history(db,key,cards))==2 and b"SECRET1" in blind.export(db,key,cards)
    assert blind.history(db,"other",cards)==[]


@pytest.mark.parametrize("choice",[True,"1",3,-2,None])
def test_invalid_blind_choice(tmp_path,choice):
    with pytest.raises(ValueError):
        blind.submit(tmp_path/"record.sqlite","demo",samples(),"bad",choice)


def test_only_local_blind_decisions_are_accepted(tmp_path,monkeypatch):
    app=FastAPI()
    app.include_router(api.router)
    cards=samples()
    monkeypatch.setattr(api,"cards",lambda:(digest(cards),cards))
    monkeypatch.setattr(api,"HOME",tmp_path)
    monkeypatch.setenv("INVESTOR_HORIZON_BOOK",str(tmp_path/"q.sqlite"))
    c=TestClient(app)
    assert c.get("/horizon").status_code==404
    assert c.get("/horizon/files/cards.json").status_code==404
    path="/horizon/blind/"
    response=c.get(path+"state")
    assert response.headers["cache-control"]=="no-store" and b"SECRET" not in response.content
    q=dict(token=response.json()["current"]["token"],choice=-1)
    header={"x-investor-blind":"h1"}
    def submit(body,headers=header):
        return c.post(path+"answer",json=body,headers=headers)
    assert submit(q,{}).status_code==403
    assert submit(q,dict(header,origin="https://outside.example")).status_code==403
    assert submit(dict(q,choice=True)).status_code==422
    assert submit(dict(q,answer="secret")).status_code==422
    assert submit(q).json()["matches"]==1
    assert submit(q).status_code==409
    assert b"SECRET1" not in c.get(path+"history.csv").content
    assert c.get(path+"state").json()["done"]==1
