"""Свойства общего счёта и парных сравнений. Без закрытых данных."""
from datetime import date, timedelta
from decimal import Decimal as D
from itertools import permutations
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backtesting.blend import shortlist
from research.blend import review
from research.blend_audit import explained, positions
from research.blend_extra import grid_extra
from research.blend_metrics import annual, bootstrap, family_value
from research.blend_plan import Trial, register, spec, ledger
from risk.blend import modifier, signals, weights
from web.app import app
from web.routers import blend


def test_identical_trend_risk():
    models=["channel","average","momentum","strength","mean"]
    assert weights(models,"base")==weights(models+["channel"],"base")
    assert weights(models[:3],"base")=={"trend":1}
    assert sum(weights(models,"weighted").values())==1
    with pytest.raises(ValueError):
        weights(["average"],"weighted")


def test_cannot_multiply_votes():
    items=[("average","enter"),("channel","enter"),("mean","flat")]
    ref=signals(items)
    assert ref["owner"]=="average"
    for order in permutations(items):
        assert signals([*order,items[0]])==ref
    assert signals(items,reverse=True)["owner"]=="channel"
    with pytest.raises(ValueError):
        signals([*items,("mean","exit")])


def test_conflict_and_protect_owner():
    items=[("average","exit"),("channel","enter")]
    assert signals(items)["action"]=="conflict"
    assert signals(items,"average")["action"]=="sell"
    assert signals(items,"channel")["action"]=="keep"
    assert signals([("mean","enter"),("channel","enter")],confirm=True)["owner"]=="mean"
    assert signals([("channel","enter")]*3,confirm=True)["action"]=="confirm"


@pytest.mark.parametrize("rho,allowed",[(None,0),(.75,0),(.74,1),(-.99,1)])
def test_correlation_cutoff(rho,allowed):
    f=SimpleNamespace(pair=lambda s,t,d:rho)
    assert modifier(f,{},"corr","A","d",["B"])[0]==allowed


def test_timing_and_missing_context():
    f=SimpleNamespace(context={"d":{"reduce":True}},sigma=lambda s,d:.04)
    assert modifier(f,{},"vol","A","d",[])[0]==D(".5")
    assert modifier(f,{},"primary","A","d",[])[0]==1
    assert modifier(f,{},"regime","A","d",[])[0]==D(".5")
    assert modifier(f,{},"regime","A","before",[])[0]==1
    assert modifier(f,{},"half","A","d",[])[0]==D(".5")


def test_omission_before_ranking_and_no_future():
    rows=[dict(day="a",eligible=list("ABCDE")),dict(day="b",eligible=list("EDCBA"))]
    by=shortlist(rows,"BCDE")
    assert by["D","a"]=="enter" and ("A","a") not in by
    assert by["B","b"]=="exit"
    assert shortlist(rows[:1],"BCDE")=={k:v for k,v in by.items() if k[1]=="a"}


def test_budget_empty_is_not_effect():
    ev=dict(kind="budget",symbol="A",lots=0,requested=0,rule="Лимит",factor=D(".5"),reason="Нет мест",caps={})
    rows=[dict(day="a",equity=D(100000),owners={},shares={},attribution={},events=[ev],paused=False,income=0)]
    r=review(Trial("A","pair","vol"),rows)
    assert r["binding"]==0 and r["filters"]["Нет мест"]==1
    ev["lots"]=2
    with pytest.raises(ValueError):
        review(Trial("A","pair"),rows)


@pytest.mark.parametrize("v",["0.01","-0.01","55.77"])
def test_exact_attribution(v):
    vals={k:100000 for k in ("cash","pair","mean","strength","other","pair_mean","pair_strength")}
    vals["pair_both"]=D(100000)+D(v)
    r=family_value("pair",vals)
    assert sum(D(str(x["shapley"])) for x in r)==D(v)
    assert all(x["last"]==float(v) for x in r)


def test_pair_identical_dates_and_tail():
    rows=[dict(day=(date(2019,1,1)+timedelta(days=i)).isoformat(),equity=100+i) for i in range(56)]
    result=bootstrap({"a":rows,"b":rows},[("a","b")],draws=1000,tests=2)[0]
    assert result["lower"]==0==result["annual"] and result["tail"]==15 and result["order"]==25
    with pytest.raises(ValueError):
        bootstrap({"a":rows,"b":rows[1:]},[("a","b")],draws=1000,tests=2)


def test_year_rolls_without_new_cash():
    rows=[dict(day=d,equity=D(n),shares={}) for d,n in
          [("2021-12-29",100),("2021-12-30",120),("2022-01-03",60)]]
    a,b=annual("pair",rows)
    assert a["net"]==20 and b["net"]==-50 and b["initial"]==a["final"]


def test_diagnostic_uses_solo_size_separately():
    src="A/2017-02-02"
    live=[dict(day="2017-02-03",shares={"A":10},equity="100030",events=[
        dict(kind="buy",symbol="A",quantity=10,amount="100",model="mean",source=src),
        dict(kind="right",symbol="A",amount="20")])]
    market=SimpleNamespace(rows={"A":{"2017-02-03":{"close":"11"}}})
    assert positions(live,market)[src]["profit"]==30
    x=list(explained([dict(run="a",model="mean",solo_result=30,joint_result=None,owner=None,reason="Пауза")]))
    assert x[0]["missed_net"]==30 and x[0]["joint_net"]==0


def test_separate_registrations(tmp_path):
    book=tmp_path/"lab.sqlite"
    key,streams=register(tmp_path,book)
    assert register(tmp_path,book)==(key,streams)
    assert ledger.audit(book)["events"]==7
    t=set(spec()["trials"])
    extra={r.key for r in grid_extra()}
    assert len(t)==432 and len(extra)==36 and not t&extra


def test_no_release(tmp_path,monkeypatch):
    monkeypatch.setattr(blend,"HOME",tmp_path)
    c=TestClient(app)
    assert c.get("/blend").status_code==404
    assert c.get("/blend/files/private.db").status_code==404
    (tmp_path/"published").write_text("../unsafe")
    assert c.get("/blend").status_code==503
