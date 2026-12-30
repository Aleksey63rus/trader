"""H8. Проверки пассивных ориентиров на коротких искусственных рядах."""
from decimal import Decimal as D
import json

import pytest

from market_data.snapshots import digest
from research import structure_bench as b


def test_locked_sources_reject_substitution_and_network_fallback(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"HOME",tmp_path)
    folder = tmp_path/"bench_sources"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        b.snapshot("no-data","https://www.cbr.ru",False)
    (folder/"ruonia.html").write_bytes(b"tampered")
    (folder/"ruonia.html.json").write_text('{"url":"https://www.cbr.ru","sha256":"other"}')
    with pytest.raises(ValueError):
        b.snapshot("ruonia.html","https://www.cbr.ru",False)


def test_nontrading_dates_collapse_without_premature_interest():
    sessions = ["2022-02-25","2022-03-24","2022-03-25"]
    ix = dict(zip(sessions,[D("1.25"),D("1.27"),D("1.28")]))
    r = b.increments(sessions,ix)
    assert r[sessions[0]]==0 and r[sessions[1]]==pytest.approx(.016)
    ix[sessions[2]] = D(2)
    assert b.increments(sessions[:2],ix)[sessions[1]]==r[sessions[1]]
    with pytest.raises(ValueError):
        b.increments(sessions+sessions,ix)


def test_index_gap_has_no_fabricated_level_or_double_count():
    dates = ["2022-02-25","2022-03-24","2022-03-25"]
    levels = {dates[0]:5000,dates[2]:4975}
    curve = b.normalized(dates,levels,["2022-03-24"])
    assert curve==[100000,100000,99500] and len(levels)==2
    assert b.score(curve)==dict(nav=99500,pct=-.5,dd=.5)
    with pytest.raises(KeyError):
        b.normalized(dates,levels,[])


def test_two_distinct_rights_and_weekend_ex_nontrading():
    days = ["2026-07-17","2026-07-20"]
    event = dict(symbol="SBER",record=days[1],last=days[0],ex="2026-07-18",amount="37.64")
    events = b.paydays(days,[event,dict(event,amount="1")])
    assert events["SBER",days[1]][0]["amount"]=="37.64"
    assert sum(D(q["amount"]) for q in events["SBER",days[1]])==D("38.64")
    with pytest.raises(ValueError):
        b.paydays(days,[event,dict(event)])
    with pytest.raises(ValueError):
        b.paydays(days,[dict(event,last="2026-07-16")])


def feed():
    days = ["2024-01-30","2024-01-31","2024-02-01"]
    marks = {("SBER",d):D(100) for d in days}
    prev = {days[0]:"2024-01-29",days[1]:days[0],days[2]:days[1]}
    bars = {("SBER",d,t):(t,100,101,99,50000)
            for d in [prev[days[0]],*days] for t in ("10:00","11:00","16:00")}
    return days,(marks,bars,prev,{})


def test_lot_prior_volume_and_fees_with_later_right():
    days,src = feed()
    _,bars,prev,events = src
    bars["SBER",prev[days[0]],"11:00"] = ("11:00",100,101,99,920)
    event = dict(symbol="SBER",amount="2",last="2024-01-30",record="2024-01-31",ex="2024-01-31")
    events["SBER",days[0]] = [event]
    events["SBER",days[1]] = [event]
    account,curve,trades,rights = b.hold(["SBER"],days,"trader",src)
    assert account["monthly"]==598 and account["fee"]>0
    t, = trades
    assert t["qty"]==90 and t["lot"]==10
    assert t["price"]==100.02 and t["end"]==99.98
    assert len(rights)==1 and t["rights"]==180 and curve[1]-curve[0]==180
    assert account["nav"]==pytest.approx(100000-598+t["net"])


def test_unfilled_corridor_is_retried_and_unexecutable_close_rejected():
    days,src = feed()
    _,bars,_,_ = src
    bars["SBER",days[0],"11:00"] = ("11:00",102,105,99,50000)
    account,curve,trades,_ = b.hold(["SBER"],days,"investor",src)
    assert curve[0]==100000 and account["monthly"]==0
    assert trades[0]["entry"]==days[1] and trades[0]["attempts"]==2
    bars["SBER",days[2],"16:00"] = ("16:00",100,102,99,5)
    with pytest.raises(ValueError):
        b.hold(["SBER"],days,"investor",src)


def test_same_month_paid_once_and_audit_hash_detects_mutations(tmp_path,monkeypatch):
    days,src = feed()
    account,*_ = b.hold(["SBER"],days[:2],"trader",src)
    assert account["monthly"]==299
    monkeypatch.setattr(b,"HOME",tmp_path)
    doc = {"rates":{"2024-01-30":0}}
    doc["proof"] = digest(doc)
    monkeypatch.setattr(b,"PROOF",doc["proof"])
    (tmp_path/"bench.json").write_text(json.dumps(doc))
    assert b.load()==doc
    doc["rates"][days[0]] = 1
    (tmp_path/"bench.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        b.load()
