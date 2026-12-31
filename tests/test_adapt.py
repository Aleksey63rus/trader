"""H9. Причинность, раздельный выбор SL и сопровождения, границы лимитов."""
from decimal import Decimal as D
from types import SimpleNamespace
from dataclasses import replace

import pytest

from backtesting.adapt import MAIN,queue,limits,resolve
from backtesting.structure import execute
from research.adapt_audit import blocks,bridge
from research.adapt_data import weekly_events
from research.adapt_sweep import recover,rsi
from trend_models.adapt import AdaptiveProtection,FEATURES,GRID,period,predict,protect
from trend_models.false_breakout import Candle,pivots


def signal(name="sweep",side=1,**kw):
    row = dict(owner=name,side=side,id="a",symbol="A",issuer="A",sector="x",
        x=dict(crisis=False),lot=1,previous=100000,short=103,day="2024-04-02",start="2024-04-03",
        tick=.01,threshold=100,snapshot=dict(floors=[97]),levels=dict(local=98 if side>0 else 102,
        close=100,atr=2,edge=96),base=1,priority=1,invalidation=97.98,
        decision={"fixed":dict(stop="own",frame=24,rule=8,timing=4)})
    return dict(row,**kw)


def test_period_rule_uses_direction_and_crisis_first():
    x = dict(crisis=False,atrp=.02,trend=1,strength=.06,adx=27)
    assert period(x)[0]==168
    assert period(dict(x,atrp=.04))[0]==4
    assert period(dict(x,trend=-1))[0]==8
    assert period(dict(x,adx=22))[0]==24
    assert period(dict(x,crisis=True))[0]==4


@pytest.mark.parametrize("name,side,expected",[
    ("sweep",1,97),("pa_turn",-1,103),("channel",1,96.5),
    ("average",1,95.5),("pullback",-1,104)])
def test_alternative_level_by_owner(name,side,expected):
    c = signal(name,side)
    assert protect(c,"zone")[0]==expected
    assert (protect(c,"own")[0]-protect(c,"pad")[0])*side==pytest.approx(.5)
    assert protect(c,"pct")[0] is None


def features():
    return dict(dict.fromkeys(FEATURES,0),crisis=0,adx=23)


def history(n=28):
    # Самый высокий отдельный результат находится у невыбранного SL.
    outcomes = [1 if (s,f)==("pad",0) else 2 if (s,f)==("pad",8)
                else 5 if (s,f)==("zone",4) else 0 for s,f in GRID]
    return [dict(id=str(i),owner="channel",side=1,day=f"2023-02-{i+1:02d}",
                 end="2023-05-01",x=features(),r=outcomes) for i in range(n)]


def test_two_stage_selector_and_unavailable_labels():
    model = AdaptiveProtection(history(),"2024-01-01")
    q = model.choose("2024-04-02",features())
    assert (q["stop"],q["frame"],q["timing"])==("pad",8,24)
    assert q["n"]==28 and q["last"]<q["cut"]
    with pytest.raises(ValueError):
        model.choose("2023-12-31",features())
    with pytest.raises(ValueError):
        AdaptiveProtection([dict(history()[0],end="2024-01-01")],"2024-01-01")


def test_duplicate_dates_cannot_fill_the_training_pool():
    train = history(12)
    model = AdaptiveProtection(train*4,"2024-01-01")
    q = model.choose("2024-04-02",features())
    assert q["n"]==12 and q["stop"]=="own" and q["frame"]==24


def test_future_labels_do_not_change_the_choice():
    c = signal("channel",features=features())
    train = history()
    baseline = predict([c],train)
    bad = dict(train[0],day="2023-12-15",end="2024-01-01",r=[-3]*len(GRID))
    assert baseline==predict([c],train+[bad])
    assert resolve(c,replace(MAIN,policy="learnTime"))==("own",4)
    assert resolve(c,replace(MAIN,policy="learnSL"))==("own",8)


def test_capital_is_reserved_before_unknown_fills_and_sector_limit():
    market = SimpleNamespace(tape={"A":{"2024-04-03":dict(bars=[("10:00",100,101,99,500)])}})
    rows = [signal(id=str(i),issuer=str(i),sector=str(i//3)) for i in range(7)]
    orders = queue(market,rows,{},MAIN,100000,100000,0)
    assert orders[2][1]["why"]=="Лимит отрасли"
    assert sum(b["n"]*b["unit"] for _,b,_ in orders)<=3000
    assert sum(b["n"]>0 for _,b,_ in orders)<=5
    assert limits(rows[0],MAIN,.08,100000,0)[3:]==(9,.005)
    assert limits(rows[0],MAIN,.15,100000,0)[3:]==(4.5,.0025)
    assert limits(rows[0],MAIN,0,100000,3200)[4]==0


def test_last_place_is_not_shared_by_two_sweep_orders():
    market = SimpleNamespace(tape={"A":{"2024-04-03":dict(bars=[("10:00",100,101,99,500)])}})
    rows = [signal(priority=10),signal("channel",issuer="B",id="b"),signal(issuer="C",id="c")]
    q = queue(market,rows,{},MAIN,100000,100000,0,residual=True)
    assert q[0][0]["owner"]=="channel"
    assert q[-1][1]["why"]=="Место пробоя занято"


def test_activation_before_the_price_based_stop_is_known():
    c = signal()
    market = SimpleNamespace(tape={"A":{c["start"]:dict(bars=[])}})
    order,b,_ = queue(market,[c],{},replace(MAIN,policy="constant",stop="pct"),100000,100000,0)[0]
    assert b["sl"] is None
    assert execute(order,b,[("10:00",100,101,97,500)],"investor")[1]=="Обе границы"
    t,_,_ = execute(order,b,[("10:00",100,101,99,500),("11:00",100,102,99,5000)],"investor")
    assert t["sl"]<t["px"] and t["sl"]!=c["invalidation"]


def test_recovery_deadline_and_earliest_extreme():
    def detect(prices):
        series = [Candle(f"2024-04-{i:02d}",f"2024-04-{i:02d}",D(105),D(low),D(close))
                  for i,(low,close) in enumerate(prices,1)]
        return list(recover(series,pivots(series,"D")))
    base = [(99,100),(98,100),(95,100),(97,100),(96,100),(92,94)]
    assert not detect(base)
    assert detect(base+[(93,96)])[0][-2:]==(5,5)
    assert detect(base+[(91,94),(92,97)])[0][-2:]==(5,6)
    assert not detect(base+[(91,93),(90,91),(91,97)])
    assert rsi([[0,0,0,i] for i in range(15)],14)==100


def test_weekly_turn_waits_for_two_closed_weeks_and_keeps_sunday():
    days = ["2024-01-01","2024-01-08","2024-01-15","2024-01-22","2024-01-29","2024-02-05"]
    rows = {d:[100,110,v,101] for d,v in zip(days,[98,97,98,96,97,90])}
    rows["2024-01-21"] = [99,105,93,101]
    tape = {d:dict(member=True,factor=1,events={}) for d in days}
    weekly_events(tape,rows,days,dict.fromkeys(days,days[0]))
    assert not tape[days[4]]["events"]["168"]
    assert tape[days[5]]["events"]["168"]==[[1,"00:00",days[5]+" 00:00",93.,"2024-01-15 00:00"]]


def test_date_blocks_and_queue_bridge_reconcile():
    a = dict(id="A",owner="channel",qty=1,net=15)
    b = dict(id="B",owner="sweep",qty=1,net=-4)
    parts = bridge([a],[b])
    assert sum(p["diff"] for p in parts)==-19
    rows = [(f"2024-{i:02d}-01",.4) for i in range(1,13)]
    assert blocks(rows,100)["lo"]==pytest.approx(.4)


def test_archive_guard(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import adapt
    monkeypatch.setattr(adapt,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as error:
        adapt.page()
    assert error.value.status_code==404
    monkeypatch.setattr(adapt,"edition",lambda:({"files":{"plans.csv":"x"}},"id"))
    for name,version,code in (("other","id",404),("plans.csv","bad",409),("plans.csv","id",503)):
        with pytest.raises(HTTPException) as error:
            adapt.download(name,version)
        assert error.value.status_code==code
