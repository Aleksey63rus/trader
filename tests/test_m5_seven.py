"""Финансовая проверка семи акций. Синтетические сессии, без доступа к закрытой выборке."""
from datetime import date, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from backtesting.m5_liquidity import limits, report, shares
from backtesting.m5_seven import MarketDay, models, quote, simulate, touch
from backtesting.portfolio import Account, Bar, Dividend, Scenario, Session
from market_data.m5_depth import primary_tape
from market_data.m5_terms import CHANGES, conditions, settlement_days, boundary
from market_data.snapshots import digest, encode
from research.m5_seven import audit
from research.m5_seven_protocol import (CAPITAL, PERIODS, Run, grid,
                                         ledger, register, record, STATS)
from research.m5_seven_publish import cash_pause, check_fill
from scenario_journal.contracts import Experiment
from web.app import app
from web.routers import seven as ui


def bars(count=25):
    start = date(2021,1,1)
    return [dict(symbol="SBER",date=(start+timedelta(days=i)).isoformat(), primary=True,pre_volume=5000,
                 valid=True, segment=0,open=100,high=102,low=98,close=100+i/100,
                 tape={"openings":{"10:00":[1000000,1000+100*i],"10:15":[1010000,5000]}})
            for i in range(count)]


def test_ex_ante_opening_is_independent_of_same_minute_volume():
    data=bars()
    now = list(limits(data))[20]
    assert now["low"]==1100 and now["median"]==1950 and now["actual"]==3000
    data[20]["tape"]["openings"]["10:00"][1]=1
    later=list(limits(data))
    assert later[20]["low"]==1100 and later[20]["median"]==1950
    assert later[21]["low"]==1100
    assert quote("SBER",data[20],"10:00",later[20]["low"]).available==1100
    assert list(limits(data,"10:15"))[20]["low"]==5000


def test_missing_volume_and_restart():
    data=bars()
    data[4]["tape"]["openings"]={}
    data[8]["tape"]["openings"]={}
    prior=list(limits(data))
    assert prior[19]["low"] is None and prior[20]["low"]==0
    data[-1]["date"]="2021-03-10"
    assert list(limits(data))[-1]["low"] is None
    assert shares(99,10)==0 and shares(100,10)==10
    assert not report([])["passes"]


def test_comparison_uses_same_observations():
    data=bars()
    data[-1]["pre_volume"]=None
    data[22]["tape"]["openings"]={}
    x=report(list(limits(data)))
    assert x["shared"]==3 and x["metrics"]["early"]["missing"]==1
    assert {v["available"] for v in x["matched"].values()}=={3}


def test_no_lookahead_signals():
    data=bars(240)
    a=models(data[:222])
    data[-1]["close"]=9999
    b=models(data)
    assert all(all(b[rule][k]==v for k,v in seq.items()) for rule,seq in a.items())


@pytest.mark.parametrize("symbol,announced,effective,kind,value,news",CHANGES)
def test_effective_dates(symbol,announced,effective,kind,value,news):
    before=(date.fromisoformat(effective)-timedelta(days=1)).isoformat()
    field=int(kind=="tick")
    assert announced<effective and news>0
    assert conditions(symbol,before)[field]!=D(value)
    assert conditions(symbol,effective)[field]==D(value)


def test_rescheduled_nvtk_step():
    assert conditions("NVTK","2026-02-02")== (1,D("0.2"))
    assert conditions("NVTK","2026-02-03")== (1,D("0.1"))


def test_t_plus_switch_and_weekend_entitlement():
    d=["2023-07-27","2023-07-28","2023-07-31","2023-08-01","2023-08-02"]
    settle=settlement_days(d)
    assert settle[d[1]]==settle[d[2]]==d[3]
    dates=[dict(date=t,valid=True) for t in [*d[:2],"2023-07-29",*d[2:]]]
    assert boundary(d[2],dates,settle)==(d[0],d[1])
    main=["2026-07-16","2026-07-17","2026-07-20","2026-07-21"]
    rows=[dict(date=t,valid=True) for t in [*main[:2],"2026-07-18",*main[2:]]]
    assert boundary("2026-07-20",rows,settlement_days(main))==("2026-07-17","2026-07-18")


def tape_rows():
    return [("2021-01-01 "+t+":00",op,op+1,lo,op,200,20000)
            for t,op,lo in [("10:00",100,99),("10:03",94,92),("10:15",100,99),("10:17",99,95)]]


def test_first_touch_uses_first_new_low_not_daily_minimum():
    quotes=tape_rows()
    tape=primary_tape("2021-01-01",quotes)
    assert touch(tape["lows"],D(96))==("10:03",D(94),200)
    late=primary_tape("2021-01-01",quotes[2:])
    assert touch(late["lows"],D(96))==("10:17",D(96),200)
    assert touch(tape["lows"],D(90)) is None
    with pytest.raises(ValueError):
        primary_tape("2021-01-01",quotes[::-1])


def synthetic(large_gap=False, missing=False):
    ticker="SBER"
    dates=["2024-01-09","2024-01-10","2024-01-11","2024-01-12","2024-01-15"]
    settled=settlement_days(dates)
    schedule,rows=[],{}
    for i,day in enumerate(dates):
        px=90 if i==2 and large_gap else 100
        quote=Bar(lot=10,tick="0.01",open=px,low=px,high=px,close=px,floor="0.01",ceiling=10000,
                  available=100000,issuer=ticker,sector="BANK",group="BANK",fresh=not (i==1 and missing))
        ds={f"D{j}":Dividend(symbol=ticker,per_share=n) for j,n in enumerate(("1.50","0.50"))} if i==2 else {}
        session=Session(opens=day+"T10:00",closes=day+"T18:40",settles=settled[day],
                        main=i>0,bars={ticker:quote} if i else {},dividends=ds)
        schedule.append((day,{ticker:D(px)},session))
        rows[day]=dict(minutes=520,tape=dict(lows=[["10:00",px*10000,px*10000,100000]],
                                             openings={"10:00":[px*10000,100000]}))
    states=["enter","hold","exit","flat","flat"]
    return SimpleNamespace(schedule=lambda run:schedule,rows={ticker:rows},settled=settled,
                           state=lambda run,s,d:states[dates.index(d)])


def test_rights_are_not_spendable_and_lagged_sale():
    market=synthetic()
    run=Run("2024","SBER","base","channel")
    curve=simulate(market,run)
    qty=curve[1]["shares"]["SBER"]
    assert curve[2]["cash"]==curve[1]["cash"] and curve[2]["income"]==2*qty
    assert curve[3]["cash"]==curve[2]["cash"] and curve[4]["cash"]>curve[3]["cash"]
    assert curve[4]["due"]==2*qty
    checks=audit(market,run,curve)
    assert checks["rights"]==2 and checks["fills"]==2
    curve[3]["cash"]+=1
    with pytest.raises(ArithmeticError):
        audit(market,run,curve)


def test_gap_blocks_new_entry_but_preserves_previous_right():
    market=synthetic(large_gap=True)
    run=Run("2024","SBER","base","channel")
    curve=simulate(market,run)
    assert curve[2]["income"]>0 and not curve[2]["shares"]
    assert [e["price"] for e in curve[2]["events"] if e["kind"]=="sell"]==[D("89.98")]
    assert audit(market,run,curve)["fills"]==2


def test_missing_open_no_invented_price():
    market=synthetic(missing=True)
    run=Run("2024","SBER","base","average")
    curve=simulate(market,run)
    assert all(not row["shares"] and row["equity"]==CAPITAL for row in curve)
    assert not audit(market,run,curve)["rights"]


def test_partial_volume_and_impossible_fill():
    market=synthetic()
    run=Run("2024","SBER","base","average")
    curve=simulate(market,run)
    market.rows["SBER"][curve[1]["day"]]["tape"]["openings"]["10:00"][1]=1
    stats=audit(market,run,curve)
    assert stats["beyond"]==stats["over_volume"]==1
    fill=next(e for e in curve[1]["events"] if e["kind"]=="buy")
    with pytest.raises(ValueError):
        check_fill(run,curve[1]["day"],fill,lambda s,d:(D(100),D(95),D(500)))


def test_passive_and_cash():
    market=synthetic()
    for strategy in ("cash","hold"):
        run=Run("2024","SBER","base",strategy)
        curve=simulate(market,run)
        checks=audit(market,run,curve)
        assert bool(checks["rights"])==(strategy=="hold")
        assert bool(curve[-1]["shares"])==(strategy=="hold")


def test_drawdown_pause_when_flat():
    market=synthetic()
    case=Scenario(capital=CAPITAL,sessions=[r[-1] for r in market.schedule(None)])
    account=Account(cash=CAPITAL,peak=120000)
    run=Run("2024","SBER","base","channel")
    result=[MarketDay(case,account,session).process(market,run,day,prices)
            for day,prices,session in market.schedule(None)]
    assert not account.positions and cash_pause(result)["idle"]==5
    result[-1]["paused"]=False
    assert cash_pause(result)["idle"]==0


def test_all_cells_registered_before_calculation(tmp_path):
    experiments=[r for p in PERIODS for r in grid(p)]
    assert len(set(r.key for r in experiments))==470
    assert all(r.comparison in {q.key for q in experiments} for r in experiments)
    assert len([r for r in experiments if r.strategy not in ("hold","cash")])==300
    db=tmp_path/"lab.sqlite"
    key,streams=register("x"*64,db,tmp_path)
    assert len(streams)==11 and ledger.audit(db)["events"]==11
    assert register("x"*64,db,tmp_path)==(key,streams)
    run=experiments[0]
    record(streams["A"],run,book=db,error="Ошибка тестового расчёта")
    values={name:1 for name in STATS}
    record(streams["A"],run,values,book=db)
    record(streams["A"],run,values,book=db)
    assert ledger.audit(db)["events"]==13
    with pytest.raises(ValueError):
        record(streams["A"],run,{**values,"fees":2},book=db)
    with pytest.raises(ValueError):
        Experiment.model_validate(ledger.history(db,streams["A"])["events"][0]["body"])


def test_readonly_view_rejects_unpublished_files(tmp_path,monkeypatch):
    monkeypatch.setattr(ui,"HOME",tmp_path)
    client=TestClient(app)
    assert client.get("/m5/seven").status_code==404
    assert client.get("/m5/seven/files/observations.sqlite").status_code==404
    assert client.get("/m5/seven/files/report.json").status_code==404
    (tmp_path/"published").write_text("../bad")
    assert client.get("/m5/seven").status_code==503
    key=digest({})
    (tmp_path/key).mkdir()
    (tmp_path/key/"report.json").write_bytes(encode(dict(admission=True)))
    (tmp_path/"published").write_text(key)
    assert client.get("/m5/seven/files/daily.csv").status_code==503
