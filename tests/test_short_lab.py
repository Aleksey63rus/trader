"""Проверки независимого входа, фильтров, срока, переносов и перезапуска."""
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from backtesting.portfolio import Bar
from backtesting.short_lab import Experiment, Steps, cover_time
from research.short_lab_plan import GATES, Trial, grid, spec
from trend_models.pullback import accepts, opportunities


def test_design_covers_all_reference_accounts_and_levels():
    trials = list(grid())
    keys = {t.key for t in trials}
    assert len(trials) == len(keys) == 2474
    assert set(spec()["trials"]) == keys
    assert all(t.reference in keys for t in trials)
    assert not any(t.name=="mirror" and t.horizon!=-1 for t in trials)
    for x in trials:
        if x.case=="base" and x.side!="long":
            assert x.key.replace("/1/base","/2/base") in keys
        if x.omit:
            assert x.purchases().omit==x.omit


def history():
    prices = [103]*18 + [98,100,94]
    days = [str(i).zfill(2) for i in range(len(prices))]
    stocks = {d:dict(close=p,open=p+1,high=p+2,low=p-1) for d,p in zip(days,prices)}
    index = {d:100 for d in days}
    index["20"] = 98
    return days, stocks, index


def test_pullback_has_no_future_data_and_uses_true_previous_low():
    days, stocks, index = history()
    a = list(opportunities(days,stocks,index,set()))
    assert len(a)==1 and a[0]["day"]=="20" and all(accepts(a[0],g) for g in GATES)
    index["21"]=10
    stocks["21"]=dict(close=180,open=170,high=190,low=160)
    assert list(opportunities(days+["21"],stocks,index,set())) == a
    stocks["19"]["low"]=94
    assert not list(opportunities(days,stocks,index,set()))


@pytest.mark.parametrize("value,flags", [(None, (1,0,0,0,0)), (106, (1,1,0,1,0)),
                                         (90,(1,1,1,0,0)), (98,(1,1,1,1,1))])
def test_weakness_and_market_are_separate(value,flags):
    days, stocks, index=history()
    index["20"]=value
    item,=opportunities(days,stocks,index,set())
    assert tuple(int(accepts(item,g)) for g in GATES)==flags


def test_interior_gap_is_unknown_and_ex_day_blocked():
    days, stocks, index=history()
    del index["09"]
    row,=opportunities(days,stocks,index,set())
    assert not row["known"] and row["index_pct"] is None and not accepts(row,"known")
    ex,=opportunities(days,stocks,index,{"20"})
    assert not any(accepts(ex,g) for g in GATES)


def test_recovery_counts_primary_flat_days_only_and_limits_loss():
    g=Steps()
    g.observe(D(90000),False)
    for _ in range(12):
        g.observe(D(89000),True)
    assert g.factor==0 and g.elapsed==0
    g.observe(D(89000),True,count=True)
    g.observe(D(89000),False,count=True)
    assert g.elapsed==0
    for _ in range(10):
        g.observe(D(89000),True,count=True)
    assert g.factor==D(".25") and g.resumes==1
    for _ in range(9):
        g.observe(D(89000),False,count=True)
    assert g.factor==D(".25")
    g.observe(D(90000),True,count=True)
    assert g.factor==D(".5")
    g.observe(D(85500),True)
    assert g.status=="pause"
    g.observe(D(80000),True)
    assert g.status=="halt"
    for _ in range(70):
        g.observe(D(110000),True,count=True)
    assert g.factor==0


def test_return_to_peak_restores_normal_size():
    g=Steps()
    for _ in range(11):
        g.observe(D(90000),True,count=True)
    assert g.resumes==1
    g.observe(D(100000),False)
    assert g.factor==1 and g.ramp==0


@pytest.mark.parametrize("day,end", [("2022-03-24","13:25"),("2024-11-07","18:25"),
                                      ("2026-03-20","18:25"),("2026-03-23","18:40")])
def test_deadlines_follow_schedule(day,end):
    assert cover_time(day)==end


def prepared(n):
    bars={}
    days=["2025-01-10","2025-01-13","2025-01-14"]
    v=SimpleNamespace(actions=lambda *args:{},number={d:i for i,d in enumerate(days)},
                      patterns={("SBER","2025-01-09"):{"high":106}},
                      rows={"SBER":{d:{"high":102} for d in days}})
    account=Experiment(v,SimpleNamespace(rows=lambda s,d:bars[d]),
                       Trial("all","investor",side="short",horizon=n))
    account.pending["SBER"]=(-1,"pullback","2025-01-09",D(104))
    q=Bar(issuer="SBER",sector="BANK",group="BANK",lot=10,tick=".01",open=100,
          high=100,low=100,close=100,floor=".01",ceiling=500,available=100000)
    session=SimpleNamespace(main=True,bars={"SBER":q},dividends={})
    return account,days,bars,session


def test_intraday_cover_uses_clock_and_actual_bars_only():
    a,days,bars,s=prepared(0)
    bars[days[0]]=[("10:01",100,101,99,20000),("18:24",93,94,91,20000),("18:26",99,100,98,20000)]
    row=a.tick(days[0],{"SBER":D(99)},s)
    assert not row["shares"] and row["carry"]==0 and not a.due
    last=row["events"][-1]
    assert last["reason"]=="Срок" and last["time"]=="18:26" and last["price"]==D("99.02")


@pytest.mark.parametrize("volume",[0,100])
def test_delayed_intraday_close_charges_full_weekend_on_remainder(volume):
    a,days,bars,s=prepared(0)
    bars[days[0]]=[("10:01",100,101,99,20000)]
    if volume:
        bars[days[0]].append(("18:25",99,100,98,volume))
    row=a.tick(days[0],{"SBER":D(100)},s)
    assert row["shares"]["SBER"]<0 and a.exit["SBER"]=="Срок"
    bars[days[1]]=[("10:00",98,99,97,20000)]
    nxt=a.tick(days[1],{"SBER":D(98)},s)
    assert not nxt["shares"] and nxt["events"][-1]["time"]=="10:00"
    assert nxt["carry"]==(-row["shares"]["SBER"]*D(100)*D(".14")*3/365).quantize(D(".01"))


def test_horizon_counts_sessions_and_stop_comes_first():
    a,days,bars,s=prepared(1)
    bars[days[0]]=[("10:01",100,101,99,20000),("18:28",99,100,98,20000)]
    assert a.tick(days[0],{"SBER":D(99)},s)["shares"]
    bars[days[1]]=[("10:28",100,105,99,20000),("10:32",106,107,105,20000),
                   ("18:25",98,99,97,20000)]
    last=a.tick(days[1],{"SBER":D(98)},s)["events"][-1]
    assert last["reason"]=="Защита" and last["time"]=="10:32"


def test_exit_on_breach_of_signal_high_and_guard_drops_old_orders():
    a,days,bars,s=prepared(3)
    bars[days[0]]=[("10:01",100,101,99,20000)]
    a.tick(days[0],{"SBER":D(106)},s)
    assert a.exit["SBER"]=="Сигнал"
    bars[days[1]]=[("10:00",104,105,103,20000)]
    assert not a.tick(days[1],{"SBER":D(104)},s)["shares"]
    a.guard.status="pause"
    a.guard.elapsed=9
    a.long_cash=D(88000)
    a.pending["SBER"]=(-1,"pullback",days[1],D(104))
    row=a.tick(days[2],{"SBER":D(99)},s)
    assert row["resumed"] and not a.pending and not row["shares"]


def test_foreign_filename_and_changed_manifest_are_rejected(tmp_path,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.routers import short_lab

    app=FastAPI()
    app.include_router(short_lab.router)
    monkeypatch.setattr(short_lab,"HOME",tmp_path)
    client=TestClient(app)
    assert client.get("/short-lab").status_code==404
    assert client.get("/short-lab/files/secret.csv").status_code==404
    (tmp_path/"published").write_text("../../",encoding="ascii")
    assert client.get("/short-lab").status_code==503
    assert client.get("/short-lab/files/fills.csv").status_code==503


def test_same_dates_and_pauses_in_evidence_controls():
    from research.short_lab_evidence import comparisons
    for period in ("A","B"):
        for fee in ("investor","trader"):
            rows=comparisons(period,fee)
            assert {name for name in rows}=={"purchases","mirror","known","cash"}
            assert rows["cash"][1] is None and rows["cash"][0].side=="short"
            for name,(a,b) in rows.items():
                if b:
                    assert a.period==b.period==period
                    assert a.guard==b.guard=="step" and a.tariff==b.tariff==fee
                    assert a.side=="both" and a.name=="both" and a.horizon==3
            assert rows["known"][1].horizon==3 and rows["mirror"][1].horizon==-1


def test_trade_export_excludes_non_primary_dates_and_saves_minute():
    from research.short_lab_publish import trade_rows
    from research.short_publish import DEAL
    trade=dict.fromkeys(DEAL)
    trade.update(symbol="SBER",opened="2025-01-10",closed="2025-01-14",source="SBER/2025-01-09")
    days=[dict(day=d,factor=f,events=[]) for d,f in
          [("2025-01-09",None),("2025-01-10","1"),("2025-01-11",None),
           ("2025-01-13","1"),("2025-01-14","1")]]
    days[1]["events"].append(dict(kind="entry",source=trade["source"],time="10:01",side=-1))
    days[-1]["events"].append(dict(kind="exit",source=trade["source"],time="10:02",side=-1,held=0))
    row,=trade_rows(days,[trade],1)
    assert row[-4:]==("10:01","10:02","2025-01-13",True)
    assert list(trade_rows(days,[trade],2))[0][-2:]==("2025-01-14",False)
    assert list(trade_rows(days,[trade],3))[0][-2:]==(None,False)
    with pytest.raises(ValueError):
        list(trade_rows(days[:-1],[trade],1))


def test_control_eligibility_excludes_ex_date_for_all_gates():
    from backtesting.short_lab import Market
    market=Market.__new__(Market)
    market.actions_cache={}
    market.patterns={("SBER","2025-01-14"):dict(ex=True,known=True,bear=True,weak=True),
                     ("GAZP","2025-01-14"):dict(ex=False,known=True,bear=True,weak=True)}
    for g in GATES:
        t=Trial("all","investor",name=g)
        assert list(market.actions(t,-1)["2025-01-14"])==["GAZP"]
    assert not market.actions(Trial("all","investor",case="no-GAZP"),-1)


def test_loan_diagnostic_has_separate_keys_and_uses_base_controls():
    from dataclasses import replace
    from research import short_lab_2022
    from risk.shorts import allowed

    primary=set(spec()["trials"])
    extra=list(short_lab_2022.grid())
    keys={t.key for t in extra}
    assert len(keys)==72 and not keys & primary
    assert len({t.reference for t in extra})==8
    assert short_lab_2022.design()["after_review"] is True
    for t in extra:
        assert replace(t,case="base").key in primary and t.reference in keys
        assert not allowed("2022-02-18","10:01",t.case)
        assert allowed("2023-01-03","10:01",t.case)


def test_loan_block_allows_closing_and_keeps_previous_positions():
    from research.short_lab_2022 import grid as extra_grid
    a,_,bars,s=prepared(3)
    a.t=next(t for t in extra_grid() if t.side=="short")
    a.pending["SBER"]=(-1,"pullback","2021-12-29",D(104))
    a.v.patterns["SBER","2021-12-29"]={"high":106}
    days=["2021-12-30","2022-01-03","2022-01-04","2022-01-05"]
    a.v.number={d:i for i,d in enumerate(days)}
    for i,d in enumerate(days):
        a.v.rows["SBER"][d]={"high":101}
        bars[d]=[("10:01",100,101,99,20000),("18:25",99,100,98,20000)]
        row=a.tick(d,{"SBER":D(99)},s)
        assert bool(row["shares"])==(i<3)
    assert row["events"][-1]["reason"]=="Срок" and row["carry"]>0
    a.pending["SBER"]=(-1,"pullback","2022-02-17",D(104))
    assert not a.plan("2022-02-18",s,False)
    assert a.events[-1]["reason"]=="Запрет"
