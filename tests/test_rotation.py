"""H10. Сигнал во времени, порядок сделок, альтернативная цена, ограничение выборки."""
from random import Random
from types import SimpleNamespace

import pytest

from backtesting.adapt import MAIN,queue
from backtesting.rotation import Rotation,unique
from backtesting.structure import execute,path
from research.rotation_check import sample
from research.rotation_mix import pick,subsets
from trend_models.price_action import candles
from trend_models.rotation import Node,confirm,direction,scan


def bars(prices):
    return candles((f"2024-04-{j:02}",p,p+1,p-1,p) for j,p in enumerate(prices,1))


def test_zz_knows_point_only_after_three_right_bars():
    b = bars([110,108,106,100,104,105,109,111,99])
    assert all(not t["point"] for t in scan(b[:6]))
    point = list(scan(b))[6]["point"]
    assert (point.index,point.known,point.sign,point.value)==(3,6,-1,99)
    assert list(scan(b))[:7]==list(scan(b[:7]))


def test_more_extreme_replaces_only_current_state_and_respects_deviation():
    b = bars([110,108,106,100,104,105,109])
    old = Node(-10,-7,-1,101)
    nodes = [old]
    assert confirm(b,6,nodes).value==99 and old.value==101 and len(nodes)==1
    assert confirm(b,6,[Node(-10,-7,1,101)]) is None


def test_trend_requires_both_swing_pairs():
    nodes = [Node(i,i+3,(-1)**i,p) for i,p in enumerate([14,10,12,9])]
    assert direction(nodes)==(-1,-1,-1)
    assert direction(nodes[:3]+[Node(3,6,-1,11)])==(0,-1,1)


def test_return_keeps_old_floor_through_new_low_and_retest():
    b = bars([110,108,106,100,104,105,109,108,94,92,91,95,98,101,102,99.5])
    states = list(scan(b))
    q = next(s for s in states[13]["signals"] if s["kind"]=="return")
    assert (q["ref"],q["extreme"],q["lag"],q["known"])==(99,90,6,"2024-04-07")
    assert not any(t["kind"]=="return" for r in states[:13] for t in r["signals"])
    test = next(s for s in states[-1]["signals"] if s["kind"]=="test")
    assert test["ref"]==99 and test["extreme"]==98.5 and not test["confirmed"]
    assert states[:14]==list(scan(b[:14]))


def test_return_expiry_and_symmetric_upper_level():
    values = [110,108,106,100,104,105,109,108]+[94]*10+[101]
    assert not any(t["kind"]=="return" for t in list(scan(bars(values)))[-1]["signals"])
    inv = [200-p for p in values[:10]+[102]]
    q = next(t for t in list(scan(bars(inv)))[-1]["signals"] if t["kind"]=="return")
    assert q["ref"]==101 and q["side"]==-1 and q["extreme"]==107


def signal(side=1):
    return dict(id="AB/2024-04-01/q",side=side,owner="sweep",issuer="AB",symbol="AB",
        sector="energy",levels=dict(local=97 if side==1 else 103,close=100,atr=2),
        day="2024-04-01",start="2024-04-02",end="2024-04-04",tick=.01,lot=1,threshold=100,
        priority=5,previous=10000,decision={"fixed":{"stop":"own","frame":24}},x={"crisis":0},
        invalidation=96.98 if side==1 else 103.02)


@pytest.mark.parametrize("side",[1,-1])
def test_price_band_activates_first_then_uses_next_bar(side):
    c = signal(side)
    rows = [["10:00",100,101,99,15000],["11:00",100-.5*side,101,99,15000]]
    m = SimpleNamespace(tape={"AB":{c["start"]:dict(bars=rows)}})
    for relax in (False,True):
        o,b,_ = queue(m,[dict(c,both_prices=relax)],{},MAIN,100000,100000,0)[0]
        trade,reason,hit = execute(o,b,rows,"investor")
        assert hit=="10:00" and bool(trade)==relax
        if trade:
            assert trade["tag"]=="11:00" and trade["risk"]<=1000
        assert execute(o,b,[["10:00",100,104,96,15000]],"investor")[1]=="Обе границы"


def test_close_precedes_reverse_and_stop_has_priority():
    c = dict(signal(),tag="11:00",px=100,quantity=10,sl=97,risk=30,fee=0)
    ds = ["2024-04-02","2024-04-03","2024-04-04"]
    row = dict(member=True,rights=0,borrow=0,close=101,factor=1,exits=[],market=0,
               bars=[["11:00",100,102,99,10000]])
    stream = {d:dict(row) for d in ds}
    a = path(c,ds,stream,"investor",0,turns={ds[0]:-1})
    assert a["exit"]==ds[1]+" 11:00" and a["reason"]=="Разворот" and a["turn_day"]==ds[0]
    assert path(c,ds,stream,"investor",0,turns={ds[0]:1})["reason"]=="Горизонт"
    stream[ds[0]]["bars"] = [["11:00",100,102,96,10000]]
    assert path(c,ds,stream,"investor",0,turns={ds[0]:-1})["reason"]=="SL"


def test_no_flip_with_broken_level_or_late_exit():
    c = signal()
    assert unique([c,signal(-1)])==[]
    t = "2024-04-03"
    day = dict(factor=1,low=98,member=True,terms=(1,".01"),volume=800)
    m = SimpleNamespace(calendar=[],number={},rates={},tape={"AB":{c["start"]:day,t:day}})
    market = Rotation(m,[c],True)
    current = dict(signal(-1),start="2024-03-29")
    trade = dict(exit="2024-04-02 11:00",net=110)
    def next_order(stamp):
        return market.after_close(current,trade,t,stamp,[[trade["exit"],3,99,"Разворот"]])
    assert next_order(c["day"])["start"]==t
    assert not next_order("2024-03-29")
    day["low"] = 96
    assert not next_order(c["day"])


def test_selection_requires_trade_count_on_both_tariffs():
    assert len(set(subsets()))==15
    table = {(t,k):dict(n=100,pct=30 if k=="P" else 10,dd=4)
             for t in ("investor","trader") for k in subsets()}
    assert pick(table)=="P"
    table["trader","P"]["n"] = 49
    assert pick(table)!="P" and len(pick(table))==1


def test_random_thinning_preserves_counts_by_side_and_year():
    pool = [dict(id=i,side=(-1)**i,day=str(2019+i//4)) for i in range(8)]
    result = sample(pool,{q["id"]:dict(pa=q["id"]%4<2) for q in pool},Random(1))
    assert sorted((q["side"],q["day"]) for q in result)==[(-1,"2019"),(-1,"2020"),(1,"2019"),(1,"2020")]


def test_archive_guard(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import rotation
    monkeypatch.setattr(rotation,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as error:
        rotation.page()
    assert error.value.status_code==404
    monkeypatch.setattr(rotation,"edition",lambda:({"files":{"mix.csv":"x"}},"id"))
    for name,version,code in (("other","id",404),("mix.csv","bad",409),("mix.csv","id",503)):
        with pytest.raises(HTTPException) as error:
            rotation.download(name,version)
        assert error.value.status_code==code
