"""H8. Инварианты риска, очереди, срабатывания защиты и повторного входа."""
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from backtesting.structure import Market,batch,daily_events,execute,path
from research.structure_data import sweep
from research.structure_study import redistribute
from trend_models.structure import allocation,budget,Config,level,MODELS
from trend_models.false_breakout import Candle,pivots,scan

DAYS = [f"2026-08-{i:02d}" for i in range(10,19)]


def case(owner="sweep",side=1,**args):
    c = dict(owner=owner,id="A",symbol="A",issuer="A",sector="z",base=10,priority=0,side=side,
          tick=.01,lot=10,threshold=100,previous=50000,short=102.45,day=DAYS[0],start=DAYS[1],
          end=DAYS[-1],levels=dict(close=100,edge=97,local=98 if side>0 else 103,atr=1.25),
          snapshot=dict(floors=[95,96]),breadth=.63,universe=20,x=dict(crisis=False,bull=True,bear=False))
    return dict(c,**args)


@pytest.mark.parametrize("name,sign,stop",[("sweep",1,97.98),("sweep",-1,103.02),
    ("average",1,95.37),("channel",1,96.68),("pa_turn",-1,103.02),("pullback",-1,103.01)])
def test_individual_invalidation_and_rounding(name,sign,stop):
    c = case(name,sign)
    assert level(c,Config())[0]==stop
    assert level(c,MODELS["control"][1])[0] is None
    assert level(c,Config(stop="atr"))[0]==100-sign*2.5


def test_budget_guards_and_fallback():
    c = case("average",snapshot=dict(floors=[]))
    assert level(c,Config())[0]==97.5
    def plan(px,**changes):
        return budget(dict(c,**changes),Config(),px,100000,100000,0)
    assert plan(95)["why"]=="Неверная сторона SL"
    assert plan(115)["why"]=="Риск выше 10%"
    assert plan(100,previous=50)["why"]=="Бюджет или лот"
    assert plan(100)["n"]*plan(100)["unit"]<=1000
    c.update(parent="B",support=96,left=80)
    assert budget(c,Config(split=True),100,100000,100000,0)["risk"]==80


def test_allocation_respects_stress_and_drawdown():
    c = case()
    assert allocation(c,0,True)==("Рост",3,1,20,.01)
    assert allocation(c,.08,True)[3:]==(10,.005)
    c["x"]["crisis"] = True
    assert allocation(c,.15,True)==("Стресс",1,1,2.5,.0025)
    c["x"].update(crisis=False,bear=True,bull=False)
    c["breadth"] = .37
    assert allocation(c,0,True)[:3]==("Снижение",1,3)


def test_sector_and_issuer_compete_before_execution():
    orders = [case(issuer=s,id=s,base=i) for i,s in enumerate(["A","B","B","C"])]
    market = SimpleNamespace(tape={"A":{DAYS[1]:dict(bars=[])}})
    q = batch(market,orders,{},Config(dynamic=True),100000,100000,0)
    assert [b["why"] for _,b,_ in q]==["","","Эмитент занят","Лимит отрасли"]
    assert [p[0]["id"] for p in q][:2]==["C","B"]


def test_prior_level_is_known_and_only_first_breach_qualifies():
    candles = [[0,105,lo,100] for lo in [99,97,95,96,98,94]]
    assert sweep(candles,1)==2
    assert sweep(candles+[[0,106,92,97]],1) is None
    assert sweep(candles[:-2]+[candles[-1]],1) is None
    seq = [Candle(d,d,D(h),D(l),D(100)) for d,(h,l) in zip(DAYS,[
        (103,97),(104,96),(105,95),(104,97),(102,99),(106,94)])]
    assert not list(scan(seq,pivots(seq,"D")))


def test_daily_pivot_only_after_second_right_close_and_no_future_revision():
    stream = {d:dict(member=True,factor=1,high=100,low=y,events={})
              for d,y in zip(DAYS,[94,95,91,92,93,98,90,99,96])}
    daily_events(stream,DAYS[:6])
    events = list(stream[DAYS[5]]["events"]["24"])
    assert events==[[1,"00:00",DAYS[5]+" 00:00",91,DAYS[2]+" 00:00"]]
    assert not stream[DAYS[4]]["events"]["24"]
    daily_events(stream,DAYS)
    assert stream[DAYS[5]]["events"]["24"]==events
    stream[DAYS[3]]["factor"] = 2
    daily_events(stream,DAYS)
    assert not stream[DAYS[5]]["events"]["24"]


@pytest.mark.parametrize("side",[1,-1])
def test_wait_next_hour_and_stop_in_entry_bar(side):
    c = case(side=side)
    b = budget(c,Config(fb=8),None,100000,100000,0)
    first = ("10:00",100,101,99,80000)
    bar = ("11:00",100+.1*side,105,95,80000)
    after = ("12:00",100-5*side,107,93,80000)
    assert execute(c,b,[bar,after],"investor")[1]=="Обе границы"
    assert execute(c,b,[first],"investor")[0] is None
    t,reason,tag = execute(c,b,[first,bar,after],"investor")
    assert t["tag"]=="11:00" and tag=="10:00" and reason=="Вход"
    s = {DAYS[1]:dict(bars=[first,bar,after],close=100,events={"8":[]},factor=1)}
    r = path(t,[DAYS[1]],s,"investor")
    assert r["reason"]=="SL" and r["exit"].endswith("12:00") and r["r"]<-1


def test_repeat_needs_new_confirmation_after_exit():
    c = case("channel",px=100,sl=96)
    t = {d:dict(member=True,factor=1,events={"8":[]},exits=[],market=0,close=101,low=99,
                terms=[10,.01],volume=80000) for d in DAYS}
    m = Market.__new__(Market)
    m.calendar,m.number,m.tape,m.market = DAYS,{d:i for i,d in enumerate(DAYS)},{"A":t},{DAYS[4]:dict(n=20,breadth=.62)}
    watch = dict(order=c,exit=DAYS[2]+" 11:00",left=45,level=None)
    assert not m.retry(watch,DAYS[4],DAYS[5],8)
    ev = [1,"11:00",DAYS[4]+" 11:00",98,DAYS[2]+" 10:00"]
    t[DAYS[4]]["events"]["8"] = [ev]
    assert not m.retry(watch,DAYS[4],DAYS[5],8)
    ev[-1] = DAYS[3]+" 11:00"
    repeat = m.retry(watch,DAYS[4],DAYS[5],8)
    assert repeat["parent"]=="A" and repeat["end"]==c["end"] and repeat["left"]==45
    assert level(repeat,Config())[0]==97.98
    t[DAYS[4]]["exits"] = ["channel"]
    assert m.retry(watch,DAYS[4],DAYS[5],8)=="cancel"


def test_rights_summed_at_first_session():
    rows = [dict(symbol="X",ex=DAYS[2],value=v,evidence="дивиденд") for v in ["1.51","3.49"]]
    stream = {"X":{DAYS[4]:dict(rights=0.)}}
    changed = redistribute([DAYS[0],DAYS[4]],stream,rows)
    assert len(changed)==1 and stream["X"][DAYS[4]]["rights"]==5


def test_edition_and_csv_validation(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import structure
    monkeypatch.setattr(structure,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as error:
        structure.page()
    assert error.value.status_code==404
    monkeypatch.setattr(structure,"edition",lambda:({"files":{"pairs.csv":"x"}},"id"))
    for file,version,code in (("x","id",404),("pairs.csv","bad",409),("pairs.csv","id",503)):
        with pytest.raises(HTTPException) as error:
            structure.download(file,version)
        assert error.value.status_code==code
