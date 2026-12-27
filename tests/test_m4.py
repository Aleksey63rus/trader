"""М4. Ручное движение средств, ограничения, причинность, продолжение и локальное API."""
from datetime import timedelta
from decimal import Decimal as D
import json

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from backtesting.examples import A, B, C, CASH_ONLY, MANUAL, bar, examples, session, vote
from backtesting.portfolio import Scenario, simulate
from backtesting.replay import pack, resume, save_point
from market_data.snapshots import checksum, digest
from research.m4 import audit, build
from risk.sizing import Inventory, Policy, Protection, grid, size
from web.app import app
from web.routers.portfolio import samples

HEADER = {"X-Investor-Lab": "m4"}


def sizing(cash=12030, *, q=None, policy=CASH_ONLY, stop=96, **levels):
    book = Inventory(cash=cash, peak=cash)
    return size(book, D(0), policy, A, q or bar(), Protection(stop=stop, **levels))


def case_with(second, **signal):
    return Scenario(policy=MANUAL, sessions=[session(1, signals={A: vote(**signal)}), session(2, {A:second})])


def events(days, kind):
    return [e for day in days for e in day.events if e["kind"] == kind]


def test_lot_budget_cash_gap_and_minimum():
    p = sizing()
    assert (p["lot_risk"], p["caps"]["budget"], p["caps"]["cash"]) == (45, 22, 12)
    assert (p["lots"], p["shares"], p["cost"], p["cash_left"]) == (12, 120, 12030, 0)
    assert (p["before"], p["after"], p["risk"], p["gap_risk"]) == (0, 540, 540, 1692)
    assert sizing("1002.49")["lots"] == 0
    assert sizing("1002.50")["lots"] == 1
    assert sizing("12029.99")["lots"] == 11
    assert sizing(100000)["lots"] == 22


@pytest.mark.parametrize("params", [
    dict(lot=None), dict(lot=0), dict(tick=None), dict(fresh=False), dict(trading=False),
    dict(available=99), dict(available=None), dict(ceiling=None), dict(floor=101), dict(floor=97),
    dict(group=None), dict(sector=None), dict(issuer=None), dict(open="100.005", high=101),
])
def test_bad_quote_does_not_increase_risk(params):
    plan = sizing(q=bar(**params))
    assert not plan["lots"] and plan["cash_left"] == 12030 and plan["reason"]


@pytest.mark.parametrize("levels", [dict(stop=None), dict(stop=100), dict(stop=101),
                                    dict(stop="96.005"), dict(target=99), dict(close_below=101)])
def test_bad_protection(levels):
    assert sizing(**levels)["lots"] == 0


def test_fee_tick_rounding_and_single_slippage():
    assert grid(D("2.48"), D("0.05"), up=True) == D("2.50")
    assert grid(D("2.48"), D("0.05")) == D("2.45")
    p = sizing(100000, policy=Policy(), q=bar(available=100))
    assert p["entry"] == D("100.02") and p["exit_price"] == D("95.98")
    assert (p["fee_in"], p["fee_out"], p["friction"]) == (D(".51"), D(".48"), D(".40"))
    assert p["risk"] == D("41.39")
    assert not sizing(100000, policy=Policy(), q=bar(ceiling="100.01"))["lots"]
    assert not sizing(100000, policy=Policy(), q=bar(price="0.02", tick="0.01"), stop="0.01")["lots"]


@pytest.mark.parametrize(("key","field","pct","n"), [
    ("issuer","issuer_pct",6,5), ("sector","sector_pct",9,8), ("group","group_pct",15,14),
    ("portfolio","portfolio_pct","0.10",2), ("liquidity","participation_pct","0.70",7),
    ("budget","trade_pct","0.09",2),
])
def test_each_limit(key, field, pct, n):
    policy = Policy(**(CASH_ONLY.model_dump() | {field:pct}))
    plan = sizing(100000, policy=policy)
    assert plan["caps"][key] == plan["lots"] == n


def test_existing_exposure_and_circuit_breakers():
    a = simulate(examples()["limits"])[1].account
    q = bar(C, issuer=A)
    def plan(**kwargs):
        return size(a, a.due(), Policy(**kwargs), C, q, Protection(stop=96))
    p = plan()
    assert p["caps"]["issuer"] == 0 and p["caps"]["group"] == 0
    assert p["caps"]["sector"] == 10 and p["before"] == D("1200.31")
    assert plan(portfolio_pct=1)["caps"]["portfolio"] == 0
    assert "числа" in plan(slots=2)["reason"]
    assert "уже" in size(a, a.due(), Policy(), A, q, Protection(stop=96))["reason"]
    a.peak = D("120000")
    assert "просадки" in plan()["reason"]


@pytest.mark.parametrize("name", list(examples()))
def test_manual_balances_and_deterministic_order(name):
    case = examples()[name]
    actual = simulate(case)
    assert audit(name, actual)
    for s in case.sessions:
        s.bars = dict(reversed(list(s.bars.items())))
        s.signals = dict(reversed(list(s.signals.items())))
    assert simulate(case) == actual


def test_no_overspend_or_automatic_close():
    days = simulate(examples()["cash"])
    first, second = events(days, "buy")
    assert (first["cash"],second["cash"]) == (4010,0)
    assert second["plan"]["before"] == first["plan"]["after"] == 360
    assert second["plan"]["after"] == 540
    assert days[-1].summary["unrealized"] == 90
    assert days[-1].summary["realized"] == 0 and not events(days, "sell")
    assert set(days[-1].account.positions) == {A, B}


def test_priority_over_code():
    case = examples()["cash"]
    case.sessions[0].signals[B].priority = 1
    buys = events(simulate(case), "buy")
    assert [(e["symbol"],e["quantity"]) for e in buys] == [(B,80),(A,40)]


def test_sale_before_buy_settles_later():
    days = simulate(examples()["priority"])
    assert [e["kind"] for e in days[2].events] == ["sell", "blocked", "decision"]
    assert days[2].summary["cash"] == 0 and days[2].summary["due"] == 10175
    assert days[2].events[1]["plan"]["caps"]["cash"] == 0
    assert days[3].summary["cash"] == 150
    assert [e["kind"] for e in days[3].events] == ["settle", "buy"]


def test_realized_and_unrealized_with_partial_fill():
    days = simulate(examples()["halt"])
    assert days[2].account.positions[A].stale
    assert days[3].summary["pending"] == 1
    assert [(e["quantity"],e["pnl"]) for e in events(days,"sell")] == [(40,20),(60,-90)]
    assert (days[4].summary["unrealized"],days[4].summary["realized"]) == (45,20)
    assert days[-1].account.fees == 50 and days[-1].account.realized == -70


def test_dividend_split_halt_and_gap():
    days = simulate(examples()["actions"])
    assert days[2].account.rights == {"DIV":240}
    p = days[3].account.positions[A]
    assert (p.shares,p.stop,p.cost) == (240,48,12030)
    assert days[4].account.cash == 88210 and days[4].account.income == 240
    assert days[5].events[0]["price"] == 44
    assert days[5].account.realized == -1530
    assert days[-1].account.cash == 98710


def test_entitlement_does_not_change_after_exit_or_pay_twice():
    case = examples()["actions"]
    case.sessions[2].bars[A] = bar(price=95)
    days = simulate(case)
    assert not days[2].account.positions and days[2].account.rights["DIV"] == 240
    assert days[4].account.income == 240 and days[4].account.paid == ["DIV"]
    case.sessions[-1].credits = ["DIV"]
    with pytest.raises(ValueError):
        simulate(case)


def test_adjust_delayed_entry_as_well_as_position():
    case = case_with(bar(price=50),target=108,close_below=99)
    case.sessions[1].splits = {A:2}
    p = simulate(case)[-1].account.positions[A]
    assert (p.stop,p.target,p.close_below) == (48,54,D("49.5"))


def test_ambiguous_bar_books_loss_and_shows_both():
    days = simulate(examples()["both"])
    sell, = events(days,"sell")
    assert sell["ambiguous"] and (sell["pnl"],sell["upper"]) == (-450,750)
    assert days[2].summary["equity"] == 99550
    assert not days[2].account.positions


def test_open_known_before_intraday_crossing():
    case = examples()["both"]
    case.sessions[2].bars[A] = bar(price=110,low=90)
    sell, = events(simulate(case),"sell")
    assert not sell["ambiguous"] and sell["price"] == 110
    case.sessions[2].bars[A] = bar(price=93,high=111)
    sell, = events(simulate(case),"sell")
    assert sell["price"] == 93 and sell["pnl"] == -750


def test_same_bar_exits_cannot_reuse_consumed_volume():
    case = case_with(bar(low=95,high=111,available=1000),target=108)
    day = simulate(case)[1]
    assert day.account.positions[A].shares == 100 and day.account.orders[A][0].forced
    assert not events([day],"sell")
    assert events([day],"ambiguous")
    case.sessions[1].bars[A].available = 5000
    sale, = events(simulate(case),"sell")
    assert sale["ambiguous"] and sale["pnl"] < 0


def test_human_and_program_readiness_close_exit():
    case=examples()["delay"]
    days=simulate(case)
    assert not days[1].account.positions and not days[2].account.positions
    assert events(days,"expired")[0]["source"] == "2026-02-02/DEMO-A"
    assert events(days,"buy")[0]["source"] == "2026-02-04/DEMO-A"
    assert days[3].account.positions[A].shares == 100 and days[3].account.orders[A][0].forced
    assert days[4].account.realized == -350
    signal=case.sessions[0].signals[A]
    signal.delay_minutes=0
    assert simulate(case)[1].account.positions
    signal.ready=case.sessions[1].opens
    assert not simulate(case)[1].account.positions
    signal.ready+=timedelta(minutes=1)
    assert not simulate(case)[1].account.positions


@pytest.mark.parametrize("second", [session(2, main=False), session(2, {A:bar(trading=False)}),
                                    session(2, {})])
def test_no_late_entry_after_inaccessible_opening(second):
    case = Scenario(sessions=[session(1, signals={A:vote()}), second, session(3)])
    days = simulate(case)
    assert not events(days, "buy")
    assert events(days, "expired")[0]["expires"] == "2026-02-04T00:00:00"
    assert not days[-1].account.orders


@pytest.mark.parametrize("third", [bar(lot=None, price=90), bar(available=None, low=95)])
def test_stop_remains_due_when_execution_is_unavailable(third):
    case = Scenario(sessions=[session(1, signals={A:vote()}), session(2), session(3,{A:third}),
                              session(4, main=False), session(5)])
    days = simulate(case)
    assert days[2].account.orders[A][0].forced
    assert days[3].account.positions[A].stale
    assert not days[4].account.positions and len(events(days,"sell")) == 1


def test_residual_risk_uses_the_worse_mark_after_a_gap():
    case = examples()["both"]
    case.sessions[2].bars[A] = bar(price=91, available=500)
    day = simulate(case)[2]
    assert day.account.positions[A].shares == 50
    assert day.account.orders[A][0].forced
    assert day.summary["risk"] == 475


def test_pending_credit_is_not_spendable():
    case = examples()["priority"]
    case.sessions[2].settles += timedelta(days=2)
    day = simulate(case)[3]
    assert not day.account.positions and day.account.cash == 0
    assert day.account.due() == 10175 and day.summary["equity"] == 10175


def test_shorter_portfolio_rejects_corrupt_or_missing_inputs():
    with pytest.raises(ValidationError):
        session(1, {A:bar(open=None)}, signals={A:vote()})
    case = examples()["both"]
    with pytest.raises(ValueError):
        simulate(case, until=5)
    days = simulate(case)
    days[1].events[-1]["cash"] += 1
    with pytest.raises(ValueError):
        audit("both", days)


def test_execution_uses_no_future_close_or_volume():
    case = examples()["actions"]
    before=simulate(case)
    case.sessions[1].bars[A] = bar(available=1200,high=125,close=120)
    case.sessions[5].bars[A] = bar(price=30)
    after=simulate(case)
    assert before[0] == after[0] and before[1].events == after[1].events
    assert before[1].summary["equity"] != after[1].summary["equity"]
    assert simulate(case,until=5) == after[:5]


@pytest.mark.parametrize("states",[("hold",)*3,("unknown","enter","enter"),("enter","flat","hold"),
                                   ("enter","exit","enter"),("flat",)*3])
def test_family_can_abstain(states):
    case=case_with(bar())
    case.sessions[0].signals[A]=vote(*states)
    assert not events(simulate(case),"buy")


def test_missing_price_blocks_other_increase_and_keeps_warning():
    case=examples()["limits"]
    case.sessions[1].bars[C]=bar(C,sector="OTHER",group="OTHER")
    case.sessions[1].signals[C]=vote()
    case.sessions[2].bars[C]=bar(C,sector="OTHER",group="OTHER")
    del case.sessions[2].bars[A]
    last=simulate(case)[-1]
    assert last.account.positions[A].stale and C not in last.account.positions
    assert events([last],"warning") and "оценки" in events([last],"blocked")[0]["reason"]


def test_deferred_sale_survives_unknown_lot():
    case=examples()["halt"]
    case.sessions[2].bars[A]=bar(lot=None)
    day=simulate(case)[2]
    assert day.account.positions[A].shares==100 and day.account.orders[A][0].forced
    assert "лот" in events([day],"warning")[0]["reason"]


def test_calendar_validation():
    with pytest.raises(ValidationError):
        Scenario(sessions=[session(1),session(1)])
    with pytest.raises(ValidationError):
        session(1,signals={A:vote(ready="2026-02-02T17:59")})
    with pytest.raises(ValidationError):
        session(1,splits={A:2},dividends={"D":dict(symbol=A,per_share=1)})
    with pytest.raises(ValidationError):
        bar(price=100,high=99)
    with pytest.raises(ValidationError):
        bar(price=100,lot=1.5)


def test_resume_all_intermediate_dates_including_damage(tmp_path):
    for case in examples().values():
        days=simulate(case)
        for i in range(1,len(days)):
            key=save_point(tmp_path,case,simulate(case,until=i))
            assert save_point(tmp_path,case,days[:i])==key
            assert resume(tmp_path,key)["proof"]==digest(pack(case,days))
    path=tmp_path/(key+".json")
    data=json.loads(path.read_bytes())
    data["days"][-1]["account"]["cash"]="12345"
    path.write_text(json.dumps(data),encoding="utf8")
    with pytest.raises(ValueError):
        resume(tmp_path,key)
    with pytest.raises(ValueError):
        save_point(tmp_path,case,days[:i])
    with pytest.raises(ValueError):
        resume(tmp_path,"../book")


def test_report_reproducible(tmp_path):
    out=build(tmp_path)
    assert build(tmp_path)==out
    checks=json.loads((out/"checksums.json").read_bytes())
    assert len(checks)==6 and all(checksum(out/file)==proof for file,proof in checks.items())
    assert json.loads((out/"report.json").read_bytes())["audit"]==dict(
        days=34,operations=25,events=54,restored=27,reversed=7)
    html=(out/"index.html").read_text(encoding="utf8")
    assert "/static/" not in html and 'data-offline="yes"' in html


def test_api_isolated_from_journal(tmp_path,monkeypatch):
    monkeypatch.setenv("INVESTOR_M4_HOME",str(tmp_path/"points"))
    monkeypatch.setenv("INVESTOR_M2_HOME",str(tmp_path/"journal"))
    client=TestClient(app)
    get=client.get("/portfolio")
    assert get.status_code==200 and "Риск и учебный портфель" in get.text
    assert "/portfolio" in client.get("/").text
    source=client.get("/api/m4/examples").json()
    assert source["cases"]==samples()["cases"]
    assert not list(tmp_path.iterdir())
    demo=source["cases"]["actions"]
    body={"case":demo["case"],"save_at":4}
    assert client.post("/api/m4/run",json=body).status_code==403
    assert client.post("/api/m4/run",json=body,headers=HEADER|{"origin":"http://elsewhere"}).status_code==403
    assert client.post("/api/m4/run",json=body|{"save_at":99},headers=HEADER).status_code==422
    point=client.post("/api/m4/run",json=body,headers=HEADER).json()
    assert len(point["days"])==4 and len(list((tmp_path/"points").iterdir()))==1
    restored=client.post("/api/m4/restore",json={"key":point["key"]},headers=HEADER).json()
    assert restored["proof"]==demo["proof"] and restored["days"]==demo["days"]
    assert not (tmp_path/"journal").exists()


def test_api_calculator_on_selected_date():
    client=TestClient(app)
    data=samples()
    raw=data["calculator"]
    def quote(**overrides):
        return client.post("/api/m4/size",headers=HEADER,json=raw|overrides)
    assert D(str(quote().json()["risk"]))==540
    assert quote(case=data["cases"]["cash"]["case"],through=2).json()["lots"]==0
    assert quote(quote=raw["quote"]|{"available":0}).json()["lots"]==0
    assert quote(quote=raw["quote"]|{"open":"NaN"}).status_code==422
    assert quote(policy=raw["policy"]|{"slippage":-1}).status_code==422
    assert quote(real=True).status_code==422
