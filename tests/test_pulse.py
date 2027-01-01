"""H12. Доступность данных, причинность, контроль портфеля и отказ при подмене выпуска."""
from copy import deepcopy

import pytest

from backtesting.pulse import AfterRisk,choose_frame
from research.pulse_intraday import minute_rows
from research.pulse_mix import SETS, FULL, choose, marginal
from research.pulse_study import change, paired_scores, verdict
from trend_models.pulse import check_bar, compress, first, hourly_match, measure, slots
from trend_models.pulse_warning import admitted, evaluate, frequency, signals, structure


def event(side=1):
    return dict(id="e",symbol="T",day="2026-01-19",breach="2026-01-16",level=100,side=side)


def test_calendar_short_day_and_stop():
    assert slots("2022-03-24")==tuple(range(10,13))
    assert slots("2022-03-10")==()
    assert slots("2024-11-07")[0]==13
    assert slots("2026-09-14")==tuple(range(10,18))


def test_invalid_moex_minute_when_close_below_low():
    assert not check_bar((724,3303.5,3307,3302.5,3300,889))
    assert not check_bar((724,1,2,.5,1.2,2.5))


def test_minute_matches_each_full_hour_and_checks_order():
    rows = [(600,100,104,98,102,20),(601,102,103,99,103,40)]
    assert hourly_match(rows,(100,104,98,103,60))
    assert not hourly_match(rows[::-1],(102,104,98,102,60))
    assert not hourly_match(rows,(100,104,98,103,61))


def test_keep_valid_hour_even_if_one_is_bad():
    data = [("2025-12-02 10:13:00",3,4,2,4,50),("2025-12-02 11:00:00",1,2,1,1,7)]
    errors = []
    result=minute_rows(data,"2025-12-02",{10:data[0][1:],11:(1,2,1,1,8)},errors)
    assert errors==[11] and result==[(613,*data[0][1:])]


@pytest.mark.parametrize("size",[1,5,15,60])
def test_common_clock_and_no_synthetic_ticks(size):
    data=[(600,3,5,2,5,7),(602,5,6,4,5,8),(660,3,3,2,2,9)]
    out=compress(data,size)
    assert 601 not in out and 660 in out
    if size!=1:
        assert out[600]==(3,6,2,5,15)
    with pytest.raises(ValueError):
        compress(data,6)


def test_reference_does_not_use_current_or_missing_days():
    bars={615:(98,101,97,101,20),630:(101,108,100,105,150)}
    prev=[{615:(1,2,1,2,10)} for _ in range(20)]
    r=measure(event(),"return",15,bars,prev,True)
    assert r["rvol"]==2 and r["spike"] and r["known"]=="10:30"
    assert r==measure(event(),"return",15,{615:bars[615]},prev,True)
    assert measure(event(),"return",15,bars,prev[:-1],True)["rvol"] is None
    assert measure(event(),"return",15,bars,prev,False)["rvol"] is None


@pytest.mark.parametrize("side",[1,-1])
def test_recovery_must_follow_breach(side):
    bars={600:(101,104,101,103,10),605:(103,104,98,99,40),610:(99,101,98,101,500)}
    if side<0:
        bars={k:(200-o,200-l,200-h,200-c,v) for k,(o,h,l,c,v) in bars.items()}
    assert first(bars,100,side,"return",False)["gap"]
    p=first(bars,100,side,"return",True)
    assert p["t"]==605 and p["ambiguous"] and not p["reaction"]
    assert first(bars,100,side,"breach",True)["t"]==605
    assert first(bars,100,side,"test",False)["t"]==605


def test_two_session_hold_cannot_change_initial_group():
    raw=dict(event(),check="c",until="z",turn=False,mixed=True,pa=True,lag=2,rvol=1.2,held=False)
    record=dict(id="e",warning=None,first_change=None)
    card=dict(h4=0,h8=-1)
    bars=dict(rvol=2,reaction=True)
    t,t2=structure(raw,record,card,bars,{})
    other,later=structure(dict(raw,held=True),record,card,bars,{})
    assert t==other and t["group"]==1 and "held" not in t
    assert later["group"]==2 and t2["group"]==0 and later["available"]=="c"
    assert signals(raw,card,dict(rvol=None))["reaction"] is False


def test_prediction_cutoff_uses_mature_labels_only():
    training=[dict(available="2020-09-01",until="2020-11-01",group=i%2,turn=bool(i%2))
              for i in range(80)]
    late=dict(available="2020-12-10",until="2021-01-12",group=0,turn=True)
    target=dict(available="2021-03-01",until="2021-03-30",group=0,turn=True)
    first,=evaluate(training+[late,target])
    other,=evaluate(training+[dict(late,turn=False),dict(target,turn=False)])
    assert first["train"]==80 and first["prior"]==40
    assert first["estimate"]==other["estimate"]==pytest.approx(1/6)
    assert frequency(training,2)[3]==.5
    with pytest.raises(ValueError):
        frequency([dict(target,turn=None)],0)


def test_admission_requires_direction_and_calibration():
    good=[dict(key=k,n=400,brier=.11,baseline=.12) for k in ("all","side","side")]
    bins=[dict(key="group",n=100,frequency=.2,expected=.21) for _ in range(3)]
    assert admitted(good+bins)
    bins[1]["n"]=49
    assert not admitted(good+bins)
    bins[1].update(n=100,expected=.27)
    assert not admitted(good+bins)
    bins[1]["expected"]=.2
    good[1]["brier"]=.12
    assert not admitted(good+bins)


@pytest.mark.parametrize("side",[1,-1])
def test_exit_mode_does_not_move_first_stop(side):
    p=dict(w1=side,d1=side,h4=0,h8=None)
    assert choose_frame(p,side,3)[0]==0
    assert choose_frame(p,-side,None)[0]==4
    assert choose_frame(p,side,None)[0]==8
    assert choose_frame(p,side,1.49)[0]==4
    assert choose_frame(p,side,1.5)[0]==8
    c=dict(decision=dict(fixed=dict(stop="own",frame=24)))
    old=deepcopy(c)
    assert change(c,4)["decision"]["fixed"]==dict(stop="own",frame=4)
    assert c==old


@pytest.mark.parametrize("side",[1,-1])
def test_wait_one_r_and_activate_only_after_updated_hour(side):
    g=AfterRisk(side,100,100-side*10)
    g.offer(100-side*3,"10","09")
    g.complete("11",109 if side==1 else 101,98 if side==1 else 91)
    assert g.activate("12",100-side*10) is None
    g.complete("12",110 if side==1 else 101,99 if side==1 else 90)
    assert g.activate("13",100-side*10)==(100-side*3,"10","09")
    assert g.proof=={"13":"12"}


def test_broken_level_cannot_reappear():
    g=AfterRisk(1,100,90)
    g.offer(98,"10","09")
    g.complete("11",113,97)
    g.offer(98,"10","09")
    g.complete("12",114,102)
    assert g.activate("13",90) is None


def test_shapley_all_components_and_interaction():
    values={k:len(k)+(4 if "P" in k and "Q" in k else 0) for k in SETS}
    assert len(values)==31
    assert marginal(values,"P")==pytest.approx(3)
    assert sum(marginal(values,k) for k in FULL)==pytest.approx(values[FULL])


def test_selection_respects_costs_volume_and_tie_break():
    a={(f,k):dict(n=5,pct=20,dd=0) for f in ("investor","trader") for k in SETS}
    assert choose(a)==(FULL,None)
    for t in a.values():
        t["n"]=40
    a["trader","K"]["dd"]=5
    assert choose(a)==("M",20)


def test_identical_entry_and_strict_comparison():
    q=dict(period="C",tariff="investor",id="q",entry="e",price=100,sl=90,side=1,
           qty=2,risk=20,net=0,model="base",owner="channel")
    with pytest.raises(ValueError):
        paired_scores([q,dict(q,model="exit",qty=3)])
    data={f"{p}/{f}/both/{k}":dict(pct=5+(k=="pulse"),dd=6,nav=100000)
          for f in ("investor","trader") for p in ("C","all") for k in ("control","base","main","pulse")}
    assert sum(q["passed"] for q in verdict(data))==12
    data["C/trader/both/pulse"]["dd"]=6.01
    assert sum(q["passed"] for q in verdict(data))==9


def test_equal_intervals_require_local_coverage():
    from research.pulse_intervals import cohort
    rows=[dict(symbol="A",id="a",size=n,phase="return",rvol=1) for n in (1,5,15,60)]
    assert list(cohort(rows,{"A"}))==["a"]
    assert not cohort(rows,{"B"})
    assert not cohort(rows[:-1],{"A"})
    assert not cohort(rows[:-1]+[dict(rows[-1],rvol=None)],{"A"})
    assert not cohort(rows[:-1]+[dict(rows[-1],phase="test")],{"A"})


def test_report_checks_local_version(tmp_path,monkeypatch):
    from fastapi import HTTPException
    from web.routers import pulse
    monkeypatch.setattr(pulse,"RELEASE",tmp_path)
    with pytest.raises(HTTPException) as err:
        pulse.page()
    assert err.value.status_code==404
    (tmp_path/"published").write_text("../bad")
    with pytest.raises(HTTPException) as err:
        pulse.page()
    assert err.value.status_code==503
    monkeypatch.setattr(pulse,"edition",lambda:({"files":{"scope.csv":"bad"}},"id"))
    for name,key,code in (("other","id",404),("scope.csv","x",409),("scope.csv","id",503)):
        with pytest.raises(HTTPException) as err:
            pulse.download(name,key)
        assert err.value.status_code==code
