from datetime import datetime
from decimal import Decimal as D
import json
from types import SimpleNamespace as NS

import pytest

from backtesting.exit_rules import Tracker
from backtesting.fractal import Structural
from market_data.snapshots import digest, encode
from research.fractal_paper import classify, journal, MODELS, hourly, minutes
from research.fractal_study import frames, grid, config, PROTOCOL
from trend_models.fractal_stop import Pivot, turns, structure, organize, lift, progress
from web.routers import fractals

DAY = "2026-12-22"


def candles(lows):
    return [(DAY+f" {i+9:02}:00",DAY+f" {i+10:02}:00",120-x,x) for i,x in enumerate(lows)]


def test_both_sides_wait_for_right_edge():
    seq = candles([15,14,10,11,13,14])
    assert not list(turns(seq[:4],4))
    a,b = turns(seq[:5],4)
    assert a.side==1 and b.side==-1
    assert a.center==DAY+" 11:00" and a.known==DAY+" 14:00"
    assert a.stop(D(".1"),True) is None
    assert list(turns(seq[:4]+candles([15,14,10,11,9])[4:],4))==[]
    assert list(turns(seq[:5]+candles([15,14,10,11,13,7])[5:],4))[:2]==[a,b]


@pytest.mark.parametrize("i",[0,1,3,4])
def test_equal_neighbour_rejected(i):
    values = [15,14,10,11,13]
    values[i] = 10
    assert not list(turns(candles(values),8))


@pytest.mark.parametrize("side,level,prior,wanted,single",[
    (1,100,96,"95.95","99.95"),(1,96,100,"95.95","95.95"),
    (-1,100,104,"104.05","100.05"),(-1,104,100,"104.05","104.05")])
def test_pair_is_farther_not_merely_older(side,level,prior,wanted,single):
    p = Pivot(side,8,"a","b",D(level),D(prior),"z")
    assert p.stop(D(".05"),True)==D(wanted)
    assert p.stop(D(".05"),False)==D(single)


def test_closed_hours_only_and_no_join_across_days():
    rows = [[d+f" {i:02}:00:00",103,106,99,101,10] for d in ("2026-12-21",DAY) for i in range(10,19)]
    a,b = frames(rows,(4,8),DAY+" 17:00")
    assert a[2:]==(3,1) and b[2:]==(1,1)
    a,b = frames(rows,(4,8),DAY+" 18:00")
    assert a[2:]==(4,1) and b[2:]==(2,1)


def test_malformed_bars():
    seq = candles([12,11,10,11,12])
    with pytest.raises(ValueError):
        list(turns(seq+[seq[-1]],4))
    with pytest.raises(ValueError):
        list(turns([("a","b",1,2)],4))


def test_after_hours_and_halt_keep_order():
    days = ["2022-02-25","2022-03-24"]
    events = [Pivot(1,4,"a",d,D(90),None,None) for d in
              ("2022-02-25 18:40","2022-03-23 19:00","2022-03-24 12:00")]
    out = organize(events,days,lambda d:"18:40" if d==days[0] else "13:40")
    assert out[days[1],1]==list(zip(["00:00","00:00","12:00"],events))


@pytest.mark.parametrize("side",[1,-1])
def test_steps_no_retreat_and_mirror(side):
    p = NS(side=side,stop=D(100-side*4),tick=D(".01"))
    t = Tracker()
    t.add(p,dict(price=D(100),quantity=5))
    for move,secured in [(3, -4),(4,0),(8,4),(17,12),(9,12)]:
        progress(p,t,("11:00",100,100+move,100-move,200),True)
        assert p.stop==D(100+side*secured)
    assert not lift(p,D(100)) and not lift(p,None)


def test_two_slopes_do_not_use_tomorrow():
    p = [Pivot(k,24,"x","2026-12-23 00:00",D(q),D(q-1),"a") for k,q in ((1,97),(-1,110))]
    assert structure(p,["2026-12-21",DAY])=={"2026-12-21":0,DAY:1}


def run_stop(start):
    p = NS(side=1,quantity=10,tick=D(".01"),lot=1,stop=D(95),model="channel",source="SBER/old",symbol="SBER")
    pos = object.__new__(Structural)
    pos.rule = "eight"
    bar = Pivot(1,8,"2026-12-18 09:00",DAY+" 12:00",D(101),D(100),"2026-12-17 09:00")
    pos.v = NS(atr={},levels={("SBER",8):{(DAY,1):[("12:00",bar)]}})
    pos.started = {p.source:DAY+" "+start}
    pos.log,pos.exit,pos.book,pos.track = [],{},{"SBER":p},{"SBER":Tracker(price=D(99))}
    pos.tape = NS(rows=lambda s,d:[("11:59",100,102,98,200),("12:00",100,101,98,200),("12:04",97,99,96,200)])
    sold = []
    def sale(d,p,r,n,why):
        sold.append((r[0],why))
        p.quantity -= n
    pos.sell = sale
    pos.execute(DAY,"SBER",None)
    return pos.log,sold


def test_known_now_and_gap_execution_next_print():
    log, sold = run_stop("10:10")
    assert log[0]["time"]=="12:00" and log[0]["stop"]=="99.99"
    assert sold==[("12:04","Защита")]


def test_no_backfilled_confirmation():
    assert run_stop("12:00")==([],[])


@pytest.mark.parametrize("stamp,want",[("08:59","timely"),("09:00","late"),("11:00","late")])
def test_no_paper_order_after_cutoff(stamp,want):
    plan = dict(created="2026-12-21T11:00",after="2026-12-21")
    r = dict(day=DAY,main=True,status="timely",stamp="2026-12-23T00:15")
    now = datetime.fromisoformat("2026-12-23T"+stamp)
    assert classify(plan,r,now)==want
    assert classify(plan,dict(r,status="late"),now)=="late"
    assert classify(dict(plan,after=DAY),r,now)=="warmup"


def test_paper_archived_rows_are_checked(tmp_path):
    plan = dict(protocol=PROTOCOL,models=list(MODELS),version=1,capital=100000,tariff="investor")
    (tmp_path/"active.json").write_bytes(encode(dict(plan=plan,proof=digest(plan))))
    item = dict(day=DAY,parent=digest(plan),accounts=dict.fromkeys(MODELS))
    item["proof"] = digest(item)
    path = tmp_path/(DAY+".json")
    path.write_bytes(encode(item))
    assert journal(tmp_path)[1]==[item]
    path.write_bytes(encode(dict(item,day="2020-01-02")))
    with pytest.raises(ValueError):
        journal(tmp_path)


def test_no_synthetic_fills_for_missing_minutes():
    data = {DAY+" "+tag+":00":dict(open=i,high=i+1,low=i-1,close=i,volume=10)
            for tag,i in (("08:59",95),("09:00",99),("09:02",105),("18:55",110))}
    assert [r[0] for r in minutes(data)]==["09:00","09:02"]
    assert list(hourly(data))[1]==[DAY+" 09:00:00",99,106,98,105,20]


def test_registration_and_exports():
    assert len(config()["tests"])==len({t.key for t in grid()})==322
    assert len(fractals.FILES)==13
    with pytest.raises(fractals.HTTPException) as exc:
        fractals.table("../report.json")
    assert exc.value.status_code==404
