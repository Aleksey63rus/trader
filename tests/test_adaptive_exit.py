"""H5-A. Границы информации и проверка денежных исходов на коротких лентах."""
import numpy as np
import pytest

from backtesting.adaptive_exit import evaluate,prepare_path
from trend_models.adaptive_exit import AdaptiveExitEngine,CONTROL,LIBRARY,PAIRS,initial,plan,utility
from research.adaptive_study import reserve,split
from research.adaptive_report import holm,paired,portfolio


def make(side=1):
    return dict(id="SBER/2022-01-10",start="2022-01-11",px=100.,quantity=100,side=side,lot=10,tick=.01,
         fee=0.,symbol="SBER",owner="channel",x=dict(side=side,atrp=.02,hv=.02,rv=.02,squeeze=.7,
         adx=26,trend=1,crisis=0,calm=0,channel=1,pa=0),levels=dict(close=100,edge=95,local=97,
         pivot=94,wall=93,boundary=91,atr=2,opposite=110,impulse=10),
         snapshot=dict(atr=2,trend=0,ceilings=[110],floors=[90]))


def session(rows,day="2022-01-11",**extra):
    return dict(date=day,bars=rows,close=100,prior=100,atr=2,rights=0,borrow=0,
                member=True,cover=17,exits=[],trend=0,market=0,floors=[],ceilings=[],**extra)


def bar(t,hi,lo,op=100,qty=1000,moves=()):
    return (t,hi,lo,op,op,qty,0,moves)


@pytest.mark.parametrize("side",[1,-1])
def test_library_and_risk_bounds(side):
    c=make(side)
    assert len(LIBRARY)==len(set(LIBRARY))==69 and len(PAIRS)==24
    for stop,_ in LIBRARY:
        sl=initial(stop,100,100,side,.01,c["x"],c["levels"])
        assert 1.49<=side*(100-sl)<=8.01
    for choice in range(len(PAIRS)):
        p=plan(c["id"],side,100,10,.01,100,100000,c["x"],c["levels"],choice)
        assert p["price_risk"]<=100 and not p["quantity"]%10 and p["research_only"]
    assert plan(c["id"],side,100,10,.01,1,100000,c["x"],c["levels"],0)["quantity"]==0


@pytest.mark.parametrize("side",[1,-1])
def test_prior_stop_gives_no_target_or_same_hour_fill(side):
    c=make(side)
    day=session([bar("11:00",101,99),bar("12:00",112,90),bar("13:00",105,95)])
    result=evaluate(c,[day],"pct","profit")
    assert result["reason"]=="SL" and result["exit"].endswith("13:00") and not result["reached"]


def test_partial_fills_and_capacity():
    c=make()
    day=session([bar("11:00",110,99),bar("12:00",110,99),bar("13:00",108,102,105,20),
                 bar("14:00",108,101,104),bar("15:00",101,94),bar("16:00",97,91,95)])
    q=evaluate(c,[day],"pct","parts")
    assert q["parts"]==3 and q["net"]==60 and q["reason"]=="SL"


def test_relay_ignores_pre_arm_confirmation():
    c=make()
    day=session([bar("11:00",112,98),bar("12:00",106,99),
        bar("13:00",107,101,103,moves=[("2022-01-11 12:00",102)]),
        bar("14:00",108,101,103,moves=[("2022-01-11 14:00",102)]),
        bar("15:00",103,99,101)])
    q=evaluate(c,[day],"pct","relay")
    assert q["net"]==100 and q["exit"].endswith("15:00")


def test_pause_charges_borrow_and_does_not_create_fictitious_fill():
    c=make(-1)
    dates=["2022-01-11","2022-01-12","2022-01-13"]
    stream={dates[0]:dict(factor=1,close=101,prior=100,pivots=[],bars=[("11:00",100,106,98,5000)]),
            dates[2]:dict(factor=1,close=105,prior=101,pivots=[],bars=[("10:00",105,106,104,5000)])}
    path=prepare_path(c,dates,stream)
    assert path[1]["paused"] and not path[1]["bars"]
    a=session([bar("11:00",106,98)])
    b=session([bar("10:00",106,104,105)],day=dates[2])
    q=evaluate(c,[a,path[1],b],"pct","base")
    assert q["days"]==3 and q["borrow"]>0 and q["exit"]==dates[2]+" 10:00"


def test_horizon_purge_and_reservation_ignore_early_exit():
    items=[dict(day=d,start=d,end=e,issuer=s) for d,e,s in (
        ("2019-03-01","2020-02-03","A"),("2020-12-01","2021-02-01","B"),("2021-01-01","2021-05-01","A"),
        ("2021-03-01","2021-08-01","A"),("2021-04-01","2021-09-01","B"),("2021-10-01","2022-02-01","C"))]
    train,test=split(items,2021,2021)
    assert train==items[:1] and test==items[2:5] and reserve(test)==[0,2]


def test_selector_rejects_future_and_does_not_see_future_labels():
    c=make()
    train=[dict(x=c["x"],end="2020-12-01",r=[float(j==CONTROL) for j in range(24)],aux=[1,2,0]) for _ in range(30)]
    model=AdaptiveExitEngine(train,["hv","side"])
    with pytest.raises(ValueError):
        model.choose("2020-12-01",c["x"])
    a=model.choose("2021-01-01",c["x"])
    b=model.choose("2021-01-01",dict(c["x"],mfe=90,mae=80,r=500))
    assert a==b and a["classifier"]==CONTROL
    assert model.propose(c["id"],1,100,10,.01,100,100000,c["x"],c["levels"])["plan"]["research_only"]


def test_portfolio_cash_and_drawdown():
    days=["2024-01-03","2024-01-04","2024-01-05"]
    cases=[dict(start=days[1],quantity=10,px=100)]
    metrics,curve=portfolio(cases,[dict(marks=[-2000,500],net=500)],[0],days)
    assert metrics["dd"]==2 and metrics["total"]==500 and list(curve)==[100000,98000,100500]


def test_multiple_testing_and_cluster_bootstrap():
    assert np.allclose(holm(np.array([.01,.04,.03])),[.03,.06,.06])
    data=[dict(day="2023-01-01"),dict(day="2023-02-01"),dict(day="2023-04-10")]
    bands,_,blocks=paired(data,np.ones((3,2)))
    assert blocks==2 and bands[0]["lo"]==bands[0]["hi"]==1
    assert list(utility(np.array([-4,0,7])))==[-4.5,0,5]


def test_edition_validation(tmp_path,monkeypatch):
    from web.routers import adaptive
    from fastapi import HTTPException
    monkeypatch.setattr(adaptive,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        adaptive.page()
    assert err.value.status_code==404
    monkeypatch.setattr(adaptive,"edition",lambda:({"files":{"paths.csv":"x"}},"current"))
    for name,code,status in [("x.csv","current",404),("paths.csv","other",409),("paths.csv","current",503)]:
        with pytest.raises(HTTPException) as err:
            adaptive.download(name,code)
        assert err.value.status_code==status


def test_extension_uses_only_completed_session_and_cannot_loosen():
    from backtesting.adaptive_exit import Adjustment
    a=session([bar("11:00",102,99),bar("12:00",105,97)])
    b=session([bar("10:00",100,98),bar("11:00",101,97,98)],day="2022-01-12")
    seen=[]

    def rule(state):
        seen.append(state)
        return Adjustment(stop=99)

    answer=evaluate(make(),[a,b],"pct","base",on_close=rule)
    assert len(seen)==1 and seen[0].best==5 and seen[0].date=="2022-01-11"
    assert answer["exit"]=="2022-01-12 11:00" and answer["last"]==99
    down=session([bar("10:00",100,95),bar("11:00",101,94,95)],day="2022-01-12")
    old=evaluate(make(),[a,down],"pct","base",on_close=lambda s:Adjustment(stop=90))
    assert old["reason"]=="SL" and old["last"]==96
    with pytest.raises(ValueError):
        evaluate(make(),[a],"pct","base",on_close=lambda s:Adjustment(target=99))
    q=evaluate(make(),[a,b],"pct","base",on_close=lambda s:Adjustment(exit=True))
    assert q["reason"]=="Правило" and q["exit"]=="2022-01-12 10:00"


def test_past_only_matrix(monkeypatch):
    from research import adaptive_matrix
    monkeypatch.setattr(adaptive_matrix,"conditions",lambda:{"Все":lambda x: True})
    past=[dict(x={"average":0},end="2023-12-31",r=[1]+[0]*23)]
    future=[dict(x={"average":0},day="2024-04-10",r=[-1,1]+[0]*22)]
    row=next(adaptive_matrix.conditional(past,future))
    assert row["method"]==0 and row["delta"]==-2
    future[0]["day"]="2023-12-31"
    with pytest.raises(ValueError):
        next(adaptive_matrix.conditional(past,future))
