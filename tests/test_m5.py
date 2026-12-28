"""Пилот М5 без внешних запросов и пользовательской базы."""
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal as D
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from backtesting.pilot import passive_entry, sessions, signals, simulate_trial, stop_touch, transitions
from backtesting.pilot_input import (FIRST, SNAPSHOT, VERSION, Minute, Study, Tape,
                                     capture_calendar, load_minutes, primary_sessions)
from backtesting.pilot_metrics import drawdown, metrics, paired, plain
from market_data.snapshots import digest, encode
from research.m5 import audit, exports
from research.m5_protocol import (BASKET, CAPITAL, POLICIES, UNIVERSES, WINDOWS,
                                  Trial, record, register, trials)
from scenario_journal import ledger
from trend_models.examples import fixture
from trend_models.rules import timeline
from web.app import app
from web.routers.pilot import load_report, render


def minute(tag,op,low=None):
    return Minute(tag,D(op),D(op),D(op if low is None else low),D(op),10000)


def example():
    days = [(date.fromisoformat(FIRST)+timedelta(days=i)).isoformat() for i in range(5)]
    tape = Tape(10000,(minute("10:00",100),minute("10:15",101),minute("18:39",100)))
    raw = {s:[dict(date=d,close=100) for d in days] for s in ["SBER","GAZP"]}
    study = Study(days,days,raw,{s:{d:tape for d in days} for s in raw},{})
    votes = {s:dict(zip(days,["enter","hold","exit","flat","flat"],strict=True)) for s in raw}
    return study,votes


def run(study,votes,profile="base",group="SBER",mode="channel"):
    symbols = UNIVERSES[group]
    signal = {(symbol,mode,"base"):votes[symbol] for symbol in symbols}
    trial = Trial(group,mode,profile)
    schedule = sessions(study,symbols,"10:15" if profile=="late" else "10:00")
    result = simulate_trial(study,signal,schedule,trial,POLICIES[profile],CAPITAL,symbols)
    audit(result,study,trial)
    return result


def moves(curve, kind):
    return [e for day in curve for e in day["events"] if e["kind"]==kind]


def test_all_registered_comparisons_have_a_matching_base():
    all_trials = list(trials())
    ids = {t.key for t in all_trials}
    assert len(ids)==len(all_trials)==69
    assert sum(t.rule not in ("cash","hold") for t in all_trials)==54
    assert all(t.benchmark in ids for t in all_trials)


@pytest.mark.parametrize("model",["channel","momentum","average"])
def test_reference_and_prefix(model):
    rows,_ = fixture([110,110,87,99,113,96])
    window = WINDOWS[model][1]
    states = transitions(rows,model,window)
    assert [states.get(r["day"],"unknown") for r in timeline(rows)]==[
        r["models"][model]["state"] for r in timeline(rows)]
    for stop in (198,201,203,206):
        assert all(states[k]==v for k,v in transitions(rows[:stop],model,window).items())
    data = Study([],[],{"SBER":rows},{},{})
    assert len(signals(data,WINDOWS))==9
    rows[-1]["gap_before"] = True
    with pytest.raises(ValueError):
        signals(data,WINDOWS)


def test_market_order_next_day_protection_and_realized_cost():
    study,votes = example()
    study.daily["SBER"][0]["close"] = "100.04"
    curve = run(study,votes)
    buy, = moves(curve,"buy")
    sale, = moves(curve,"sell")
    assert not curve[0]["shares"] and curve[1]["shares"]=={"SBER":199}
    assert buy["time"]=="10:00" and buy["stop"]==D("96.03")
    assert buy["price"]==D("100.02") and sale["price"]==D("99.98")
    assert curve[3]["due"]>0 and curve[4]["due"]==0
    assert curve[4]["realized"]==199*D("-0.15")
    assert curve[4]["fees"]==199*D(".11") and curve[4]["friction"]==D("7.96")


def test_partial_lot_and_price_gap_into_protection():
    study,votes = example()
    second = study.days[1]
    study.tapes["SBER"][second] = Tape(10000,(minute("10:00",95),))
    curve = run(study,votes)
    assert len(moves(curve,"blocked"))==1 and not moves(curve,"buy")
    study.tapes["GAZP"][second] = Tape(109,(minute("10:00",100),))
    assert moves(run(study,votes,group="GAZP"),"buy")[0]["quantity"]==10
    study.tapes["GAZP"][second] = Tape(99,(minute("10:00",100),))
    assert not moves(run(study,votes,group="GAZP"),"buy")


@pytest.mark.parametrize(("op","lo","price"),[(97,95,"95.98"),(92,90,"91.98")])
def test_observed_trigger_minute_and_gap(op,lo,price):
    study,votes = example()
    study.tapes["SBER"][study.days[2]] = Tape(10000,(minute("10:00",98),minute("11:06",op,lo),
                                                             minute("11:07",87),minute("18:39",110)))
    curve = run(study,votes)
    sell, = moves(curve,"sell")
    assert sell["time"]=="11:06" and sell["price"]==D(price)
    assert not curve[2]["shares"] and curve[2]["realized"]<0


def test_late_entry_excludes_earlier_low_but_existing_position_has_protection():
    study,votes = example()
    tape = Tape(10000,(minute("10:00",93),minute("10:15",100),minute("18:39",99)))
    study.tapes["SBER"][study.days[1]] = tape
    study.tapes["SBER"][study.days[2]] = tape
    curve = run(study,votes,profile="late")
    assert moves(curve,"buy")[0]["time"]=="10:15" and curve[1]["shares"]
    assert moves(curve,"sell")[0]["time"]=="10:00" and not curve[2]["shares"]
    assert stop_touch(tape.prices,D(96),"10:15") is None


def test_weekend_expiry_and_weekend_mark():
    study,votes = example()
    study.main = [study.days[i] for i in (0,2,3,4)]
    curve = run(study,votes)
    assert not moves(curve,"buy") and len(moves(curve,"expired"))==1
    study.main = [study.days[i] for i in (0,1,3,4)]
    study.daily["SBER"][2]["close"] = 110
    curve = run(study,votes)
    assert curve[2]["equity"]-curve[1]["equity"]==1990
    assert not curve[3]["shares"]


def test_delayed_buy_cannot_extend_ttl():
    study,votes = example()
    curve = run(study,votes,profile="lag")
    assert not moves(curve,"buy") and moves(curve,"expired")
    lag = run(study,votes,profile="lag",mode="hold")
    assert not lag[1]["shares"] and lag[2]["shares"]


def test_liquidity_used_once_and_delayed_settlement():
    study,votes = example()
    study.tapes["SBER"][study.days[1]] = Tape(1000,(minute("10:00",100,95),))
    curve = run(study,votes)
    assert curve[1]["shares"]=={"SBER":100} and curve[1]["pending"]==1
    assert not curve[2]["shares"] and curve[2]["due"] and not curve[3]["due"]


def test_future_data_does_not_change_past_and_balance_tampering_detected():
    study,votes = example()
    before = run(study,votes)
    study.daily["SBER"][-1]["close"] = 10
    study.tapes["SBER"][study.days[3]] = Tape(5000,(minute("10:00",78),))
    later = run(study,votes)
    assert before[:3]==later[:3] and before[3:]!=later[3:]
    before[1]["equity"]+=1
    with pytest.raises(ArithmeticError):
        audit(before,study,Trial("SBER","channel","base"))


def test_cash_and_equal_passive_have_no_phantom_sale():
    study,votes = example()
    curve = run(study,votes,mode="hold",group=BASKET)
    buys = moves(curve,"buy")
    assert len(buys)==2 and all(e["amount"]<=50000 for e in buys)
    assert not moves(curve,"sell")
    assert set(curve[-1]["shares"])==set(study.daily)
    assert curve[-1]["realized"]==0 and curve[-1]["unrealized"]<0
    cash = run(study,votes,mode="cash")
    info = metrics(cash,CAPITAL)
    assert info["final"]==CAPITAL and info["sharpe"] is None and info["average"] is None
    assert info["drawdown_pct"]==0 and info["exposure_pct"]==0


def test_time_and_cost_controls():
    study,votes = example()
    base, cost = run(study,votes),run(study,votes,"cost")
    assert cost[-1]["equity"]<base[-1]["equity"]
    assert moves(cost,"buy")[0]["price"]==D("100.04")
    q = study.tapes["GAZP"][study.days[1]].quote("GAZP","10:00")
    assert not passive_entry(q,D(990),POLICIES["base"])["quantity"]


def test_peak_trough_recovery_and_paired_resampling():
    curve = [dict(equity=D(v),day=(date(2026,1,1)+timedelta(days=i)).isoformat())
             for i,v in enumerate([100,110,88,100,111]+[111]*50)]
    result = drawdown(curve)
    assert result["drawdown_pct"]==20 and result["trough"]=="2026-01-03" and result["recovery"]=="2026-01-05"
    assert paired(curve,curve,54,draws=100)["lower"]==0
    assert paired(curve[:20],curve[:20],54,draws=100)["lower"] is None
    other = deepcopy(curve)
    other[0]["day"]="2025-12-31"
    with pytest.raises(ValueError):
        paired(curve,other,54,draws=100)


def test_iss_rejects_wrong_session_or_incomplete_page():
    def fetch(symbol,offset):
        return {"history":{"columns":["BOARDID","SECID","TRADEDATE","TRADE_SESSION_DATE","TRADINGSESSION","NUMTRADES"],
                           "data":[["TQBR",symbol,FIRST,FIRST,1,1]]},
                "history.cursor":{"columns":["INDEX","TOTAL"],"data":[[0,1]]}}
    assert primary_sessions("SBER",fetch)==[FIRST]
    for change in ("session","total"):
        data = fetch("SBER",0)
        if change=="session":
            data["history"]["data"][0][4]=3
        else:
            data["history.cursor"]["data"][0][1]=2
        with pytest.raises(ValueError):
            primary_sessions("SBER",lambda *_:data)


def test_minutes_exclude_wrong_dates_and_explicitly_reject_defects(tmp_path):
    path = tmp_path/"SBER.sqlite"
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE candles(timeframe,ts,open,high,low,close,volume,source)")
        for tag in ("09:49","10:00","10:15","18:39","18:40"):
            con.execute("INSERT INTO candles VALUES('1M',?,100,102,95,97,100,'test')",(f"{FIRST} {tag}:00",))
        con.commit()
        tape = load_minutes(path,{FIRST})[FIRST]
        assert tape.available==100 and len(tape.prices)==3
        con.execute("UPDATE candles SET low=101")
        con.commit()
        with pytest.raises(ValueError):
            load_minutes(path,{FIRST})
    finally:
        con.close()


def test_plan_is_saved_first_and_attempts_are_idempotent(tmp_path):
    cal = {"sessions":{}}
    (tmp_path/"sessions.json").write_bytes(encode(dict(data=cal,proof=digest(cal))))
    book = tmp_path/"test.sqlite"
    first = register(tmp_path,book)
    assert register(tmp_path,book)==first and ledger.audit(book)["events"]==1
    trial = Trial("SBER","channel","base")
    record(book,first["stream"],trial,reason="test failure")
    result = metrics(run(*example()),CAPITAL)
    for _ in range(2):
        record(book,first["stream"],trial,metrics=result)
    history = ledger.history(book,first["stream"])
    assert history["summary"]["attempts"]==2 and history["summary"]["admission"]=="pending"
    with pytest.raises(ValueError):
        record(book,first["stream"],trial,metrics=result|{"final":1})
    (tmp_path/"sessions.json").write_text('{"data":{},"proof":"wrong"}')
    with pytest.raises(ValueError):
        capture_calendar(tmp_path)


def test_view_reads_a_verified_saved_report_without_running_finance(tmp_path,monkeypatch):
    monkeypatch.setenv("INVESTOR_M5_HOME",str(tmp_path))
    client = TestClient(app)
    assert client.get("/pilot").status_code==404
    dates = [dict(day=(date.fromisoformat(FIRST)+timedelta(days=i)).isoformat()) for i in range(133)]
    dates.append(dict(day="2026-12-26"))
    results = {trial.key:dict(key=trial.key,curve=dates,metrics=dict(daily_proof=digest(dates)))
               for trial in trials()}
    body = dict(version=VERSION,admission=False,studied=True,evidence=dict(snapshot=SNAPSHOT),attempts=69,
                verified=9246,tests=54,protocol="test",results=results,days=134)
    key = digest(body)
    (tmp_path/key).mkdir()
    path = tmp_path/key/"report.json"
    path.write_bytes(encode(body))
    (tmp_path/"published").write_text(key)
    assert load_report(tmp_path)==body
    assert render(body,offline=True)==render(load_report(tmp_path),offline=True)
    assert "/pilot" in client.get("/").text and "/pilot" in client.get("/portfolio").text
    assert client.get("/pilot").status_code==200
    path.write_text("{}")
    assert client.get("/pilot").status_code==503
    body["results"].pop(next(iter(results)))
    changed = digest(body)
    (tmp_path/changed).mkdir()
    (tmp_path/changed/"report.json").write_bytes(encode(body))
    (tmp_path/"published").write_text(changed)
    assert client.get("/pilot").status_code==503
    (tmp_path/"published").write_text("../another")
    assert client.get("/pilot").status_code==503


def test_exports(tmp_path):
    data = run(*example())
    trial = {"metrics":metrics(data,CAPITAL),"curve":plain(data)}
    report = {"results":{"one":trial}}
    exports(tmp_path,report)
    assert len((tmp_path/"daily.csv").read_text(encoding="utf-8-sig").splitlines())==6
    assert json.loads((tmp_path/"report.json").read_bytes())==report
