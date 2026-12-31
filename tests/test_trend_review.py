"""Локальные примеры без доступа к историческому архиву."""
import pytest

from research.trend_review import observe, relative, select, states, summary


def event(i, side=1, symbol="S"):
    return dict(day=f"d{i:02d}", symbol=symbol, side=side, trend=-side, kind="return",
                lag=1, pa=[], ref=100, breach=f"d{i:02d}")


def test_disjoint_before_classification():
    events = [event(42), event(41, -1), event(21), event(22, symbol="A"),
              dict(event(19), kind="test"), dict(event(20), trend=0)]
    assert list(select(events, {e["day"]:int(e["day"][1:]) for e in events})) == [
        event(21), event(22, symbol="A"), event(42)]


def test_volume_uses_only_calendar_and_previous_twenty():
    days = list(range(22))
    series = {d:[0,0,0,0,20] for d in days}
    for d in (0, 12.5, 22):
        series[d] = [0,0,0,0,3000]
    series[21][-1] = 30
    assert relative(series, days, 21) == 1.5
    with pytest.raises(ValueError):
        relative(series, days, 19)


@pytest.mark.parametrize("side", [1, -1])
def test_date_of_observation_and_strict_hold(side):
    e = event(20, side)
    days = [f"d{i:02d}" for i in range(42)]
    series = {d:[100,102,98,100+side,20] for d in days}
    trends = [-side]*42
    trends[35] = trends[41] = side
    trends[40] = 0
    a = observe(e, days, series, trends, 20)
    assert a["held"] and a["mixed"] and not a["turn"] and a["until"] == "d40"
    assert observe(e, days[:40], series, trends, 20) is None
    series["d22"][3] = 100
    trends[40] = side
    b = observe(e, days, series, trends, 20)
    assert not b["held"] and not b["mixed"] and b["turn"]
    counts = summary([a,dict(b,rvol=1.5)])["all"]
    assert counts["high"] == {"n":1,"turn":1,"mixed":0}
    assert counts["hold"] == {"n":1,"turn":0,"mixed":1}


def test_confirmed_structure_does_not_move_into_the_past():
    levels = [10,11,12,14,12,11,10,9,10,11,12,16,13,12,11,10,11,12,13,15,14,13]
    days = [f"d{i:02d}" for i in range(len(levels))]
    series = {d:[v,v+.1,v-.1,v,1] for d,v in zip(days, levels)}
    known = list(states(series,days[:19]))
    assert known[-2:] == [0,1]
    series[days[-1]] = [20,21,19,20,1]
    assert list(states(series,days))[:19] == known
