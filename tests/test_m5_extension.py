"""Расширение М5. Синтетические данные, без биржи, журнала и отложенных цен пользователя."""
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal as D
import json
import sqlite3
from types import SimpleNamespace
from runpy import run_path

import pytest
from fastapi.testclient import TestClient

from backtesting.pilot import sessions, simulate_trial
from backtesting.pilot_input import FIRST, Minute, Study, Tape
from market_data import m5_forward as f
from market_data.m5_iss import Archive, SYMBOLS, THROUGH, candles, history, security
from market_data.snapshots import ROOT, digest, encode
from research.m5_expiry import CAPITAL, HOURS, PILOT, POLICIES, VERSION, Trial, grid
from research.m5_history import corporate, dates_for, opportunities, reconcile
from web.app import app
from web.routers import m5_extension as ui


def test_unique_controls():
    tests = list(grid())
    assert len({t.key for t, _, _ in tests}) == 54
    assert len({t.key for _, t, h in tests if h == 24}) == 18
    assert {h for _, _, h in tests} == {24,48,72}


def run(hours, gap, cancel=False, price=100):
    dates = [(date.fromisoformat(FIRST) + timedelta(days=i)).isoformat() for i in range(gap+1)]
    minutes = tuple(Minute(t, D(price), D(price), D(price), D(price), 5000) for t in ("10:00","18:39"))
    study = Study(dates, [dates[0], dates[-1]], {"SBER": [dict(date=d, close=100) for d in dates]},
                  {"SBER": {d: Tape(5000, minutes) for d in dates}}, {})
    states = {d: "enter" if i==0 else "exit" if i==1 and cancel else "hold" for i,d in enumerate(dates)}
    curve = simulate_trial(study, {("SBER","channel","base"):states}, sessions(study, ("SBER",),"10:00"),
                           Trial("SBER","channel","base"), POLICIES["base"], CAPITAL, ("SBER",), entry_hours=hours)
    return [e for row in curve for e in row["events"]]


@pytest.mark.parametrize(("gap","expected"), [(1,[24,48,72]),(2,[48,72]),(3,[72]),(4,[])])
def test_first_eligible_open(gap, expected):
    assert [h for h in HOURS if any(e["kind"]=="buy" for e in run(h,gap))] == expected


def test_cancel_and_protection():
    assert not any(e["kind"]=="buy" for e in run(72,3,True))
    assert not any(e["kind"]=="buy" for e in run(72,3,price=96))
    assert sum(e["kind"]=="expired" for e in run(24,3)) == 1
    with pytest.raises(ValueError):
        run(100,1)


def block(rows):
    return dict(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def test_iss_checked_cache_and_boundaries(tmp_path):
    a = Archive(tmp_path, offline=True)
    with pytest.raises(FileNotFoundError):
        a.get("endpoint")
    key = dict(route="endpoint", params={"iss.meta": "off"})
    (tmp_path / (digest(key)+".json")).write_bytes(encode(dict(data={"request":key}, proof="changed")))
    with pytest.raises(ValueError):
        a.get("endpoint")
    with pytest.raises(ValueError):
        security(lambda *a, **kw: {"securities":block([dict(SECID="NLMK", BOARDID="TQBR")])}, "SBER")
    with pytest.raises(ValueError):
        candles(lambda *a, **kw: {"candles":block([dict(begin="2026-12-27 00:00:00")])},
                "SBER", 24, FIRST, THROUGH)


def test_wrong_session_and_cursor():
    def response(index,code):
        return {"history":block([dict(SECID="SBER", BOARDID="TQBR", TRADEDATE=FIRST,
                                      TRADINGSESSION=code, TRADE_SESSION_DATE=None)]),
                "history.cursor":block([dict(INDEX=index, TOTAL=1)])}
    for index, code in [(3,1),(0,5)]:
        with pytest.raises(ValueError):
            history(lambda *a, **kw: response(index,code), "SBER",1,FIRST,THROUGH)


def bar(stamp, volume=1, price=100):
    return dict(begin=stamp, end=stamp, open=price, high=price, low=price, close=price, volume=volume,
                value=volume*price)


def fixture(n=204, missing=None, pause=False):
    days = [(date(2019,1,1)+timedelta(days=i+10*int(pause and i>200))).isoformat() for i in range(n)]
    daily = {d+" 00:00:00":bar(d+" 00:00:00",100) for d in days if d!=missing}
    main = {d:dict(NUMTRADES=5, TRADINGSESSION=1, VALUE=120_000_000) for d in days}
    issue = dict(main=main, old={}, weekend={}, daily=daily, tail={}, check={})
    local = dict(daily=daily, minutes={d+t:bar(d+t) for d in days for t in (" 09:49:00"," 10:00:00")}, coverage={})
    return days, local, issue


def test_screen_prefix_and_volume():
    days, local, issue = fixture()
    before = dates_for("ROSN", local, issue, [])
    assert before[199]["screen"] == "warmup" and before[200]["screen"] == "observed"
    for day in days[191:]:
        issue["main"][day]["VALUE"] = 5
    changed = dates_for("ROSN", local, issue, [])
    assert changed[200]["screen"] == "observed" and changed[201]["screen"] == "liquidity"
    assert before[:191] == changed[:191]


@pytest.mark.parametrize("pause", [True,False])
def test_restart_after_missing_observation_or_pause(pause):
    days, local, issue = fixture(pause=pause)
    if not pause:
        del issue["daily"][days[201]+" 00:00:00"]
    result = dates_for("ROSN", local, issue, [])
    assert result[201]["reset"] and result[202]["screen"] == "warmup"


def test_iss_correction_requires_tape():
    days, local, issue = fixture(1)
    stamp = days[0]+" 10:00:00"
    issue["check"] = {stamp:bar(stamp)}
    with pytest.raises(ValueError):
        reconcile(local,issue)
    issue["check"][stamp]["volume"] = 100
    result = dates_for("SBER",local,issue,[])
    assert result[0]["screen"] == "warmup" and result[0]["pre_volume"] is None


def test_unresolved_transition_not_a_loss():
    days, local, issue = fixture(21)
    result = dates_for("NVTK",local,issue,[])
    result[-1].update(close=110,high=110)
    signal, = opportunities(result,"channel",days[-1])
    assert signal["resolved"] is None and signal["h24"] == signal["h72"] == "pending"


@pytest.mark.parametrize("kind", ["weekend_closed","morning_closed"])
def test_trade_contradicting_official_notice_is_rejected(kind):
    days, local, issue = fixture(1)
    action = dict(date=days[0],type=kind)
    with pytest.raises(ValueError, match="Мосбиржи"):
        dates_for("NVTK", local, issue, [action])
    if kind == "morning_closed":
        del local["minutes"][days[0]+" 09:49:00"]
        row, = dates_for("NVTK", local, issue, [action])
        assert row["pre_status"] == kind and not row["pre_volume"]


def test_multiple_distributions_same_day():
    events = corporate()
    assert {e["symbol"] for e in events} == SYMBOLS.keys()
    assert len([e for e in events if e["date"]=="2022-12-21" and e["symbol"]=="LKOH"]) == 2
    assert all(e["effective"] is None for e in events if e["type"]=="declarations")


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(f,"now",lambda: datetime(2027,1,10,2))
    cfg = dict(plan="a"*64, through=THROUGH, embargo="2026-12-28", symbols=SYMBOLS, sizes=list(f.SIZES))
    (tmp_path/f.ACTIVE).write_bytes(encode(dict(config=cfg,proof=digest(cfg))))
    return tmp_path


def sample(day="2026-12-29", weekend=False, late=False, revise=0, gap=False):
    day0 = datetime.fromisoformat(day)
    seen = day0+timedelta(days=1,hours=10 if late else 2)
    data = {}
    tape = {(day0+timedelta(minutes=i)).isoformat(sep=" "):None for i in [589,*range(600,1120-int(gap))]}
    tape = {stamp:bar(stamp) for stamp in tape}
    daily = {day+" 00:00:00":bar(day+" 00:00:00",len(tape))}
    for s in SYMBOLS:
        info = dict(TRADEDATE=day, SECID=s, BOARDID="TQBR", TRADINGSESSION=5 if weekend else 1,
                    TRADE_SESSION_DATE=(day0+timedelta(days=int(weekend))).date().isoformat(),
                    NUMTRADES=5000+revise*int(s=="SBER"))
        data[s] = dict(main=None if weekend else info, weekend=info if weekend else None,
                       daily=daily, minutes=tape)
    return dict(day=day, data=data, cards={s:dict(ISIN=i) for s,i in SYMBOLS.items()}, observed=seen.isoformat())


@pytest.mark.parametrize("day",[THROUGH,"2026-01-01","2027-01-10"])
def test_cutoff_and_open_session(archive,day):
    with pytest.raises(ValueError):
        f.append(sample(day),archive)
    assert not (archive/f.DB).exists()


@pytest.mark.parametrize("case",[{"day":"2026-12-28"},{"weekend":True},{"late":True},{"gap":True}])
def test_archive_keeps_but_does_not_count(archive,case):
    f.append(sample(**case),archive)
    status=f.status(archive,verify=True)
    assert status["days"]==1 and status["parts"][0]["count"]==0


def test_initial_version_survives_correction(archive):
    assert f.append(sample(),archive)
    assert not f.append(sample(),archive)
    assert f.status(archive,verify=True)["parts"][0]["count"]==1
    assert f.append(sample(revise=1),archive)
    current=f.status(archive,verify=True)
    assert current["conflicts"]==current["revisions"]==1 and current["parts"][0]["count"]==0
    assert "close" not in json.dumps(current)
    with closing(sqlite3.connect(archive/f.DB)) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM receipts")
        assert db.execute("SELECT count(*) FROM receipts").fetchone()[0]==2


def test_split_into_disjoint_sections(archive,monkeypatch):
    monkeypatch.setattr(f,"SIZES",(1,1,1))
    cfg = json.loads((archive/f.ACTIVE).read_bytes())["config"]
    cfg["sizes"]=[1,1,1]
    (archive/f.ACTIVE).write_bytes(encode(dict(config=cfg,proof=digest(cfg))))
    for day in ("2026-12-29","2026-12-30","2026-12-31","2027-01-04"):
        f.append(sample(day),archive)
    f.append(sample(revise=1),archive)
    assert [p["count"] for p in f.status(archive,verify=True)["parts"]] == [0,1,1]


def test_unavailable_candidate_never_substitutes_pair(archive,monkeypatch):
    row = sample()
    def card(get,symbol):
        if symbol == "MGNT":
            raise ValueError("Справочник временно недоступен")
        return row["cards"][symbol]
    monkeypatch.setattr(f,"security",card)
    monkeypatch.setattr(f,"history",lambda get,s,c,d,end:{d:row["data"][s]["main"]} if c==1 else {})
    monkeypatch.setattr(f,"candles",lambda get,s,c,d,end:row["data"][s]["daily" if c==24 else "minutes"])
    day = f.fetch_day(row["day"])
    day["observed"] = row["observed"]
    assert day["data"]["MGNT"] == {"unavailable":"ValueError"}
    assert f.append(day,archive)
    assert f.status(archive,verify=True)["instruments"] == 6
    assert f.append(row,archive)
    assert f.status(archive,verify=True)["parts"][0]["count"] == 1
    day["data"]["SBER"] = day["data"]["MGNT"]
    day["cards"]["SBER"] = None
    with pytest.raises(ValueError):
        f.append(day,archive)


def test_archived_market_data_is_not_served(archive,monkeypatch):
    assert f.append(sample(),archive)
    with closing(sqlite3.connect(archive/f.DB)) as db:
        db.execute("DROP TRIGGER no_UPDATE")
        db.execute("UPDATE receipts SET meta=?", (encode(dict(day="2026-12-29", plan="c"*64)),))
        db.commit()
    with pytest.raises(ValueError):
        f.status(archive)
    assert not set(ui.TABLES).intersection({f.ACTIVE, f.DB, "progress.json", "report.json"})


def test_night_hook_only_if_enabled(tmp_path,monkeypatch,capsys):
    hook = run_path(str(ROOT / "data/moex_refresh.py"))["forward_after_night"]
    monkeypatch.setitem(hook.__globals__, "ROOT", tmp_path)
    calls=[]
    monkeypatch.setattr(f,"collect",lambda folder:calls.append(folder))
    args=SimpleNamespace(slot="night", symbols=None, start_from=None,till=None)
    hook(args)
    path=tmp_path/"data/journals/m5/forward"
    path.mkdir(parents=True)
    (path/f.ACTIVE).write_text("{}")
    args.slot="day"
    hook(args)
    args.slot="night"
    hook(args)
    assert calls == [path]
    monkeypatch.setattr(f,"collect",lambda folder:1/0)
    hook(args)
    assert "m5_archive_error" in capsys.readouterr().out


def test_view_checks_identity_and_never_exports_future(archive,monkeypatch):
    monkeypatch.setattr(ui, "HOME", archive)
    monkeypatch.setattr(ui, "STORE", archive)
    client=TestClient(app)
    assert client.get("/m5").status_code==404
    assert client.get("/m5/export/observations.sqlite").status_code==404
    report=dict(version=VERSION, pilot=PILOT, through=THROUGH, admission=False, protocol="a"*64,
                history={"symbols":SYMBOLS,"pre_status":{},"total":{}}, results={t.key:{} for t,_,_ in grid()},
                files=dict.fromkeys(ui.TABLES,"b"*64),verification=dict(fills=0,protective=0),saved="2026-12-28")
    folder=archive/digest(report)
    folder.mkdir()
    (archive/"published").write_text(folder.name)
    (folder/"report.json").write_bytes(encode(report))
    assert client.get("/m5").status_code==200
    assert client.get("/m5/export/events.csv").status_code==503
    (folder/"report.json").write_bytes(b"{}")
    assert client.get("/m5").status_code==503
