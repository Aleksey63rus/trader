"""H8. Проверки последовательности решений на искусственной ленте."""
from decimal import Decimal as D

import pytest

from research.structure_breakout import enter, entry_window, follow, summary
from trend_models.false_breakout import Candle, bars, fifth, levels, pivots, scan
from trend_models.fractal_stop import Pivot


def candle(n,high,low,close):
    d = f"2026-08-{n:02d}"
    return Candle(d,d,D(high),D(low),D(close))


def test_reclaim_after_known_fractal_only_once_and_prefix_is_stable():
    series = [candle(i,106,low,101) for i,low in enumerate((99,98,95,97,96,94,93),start=1)]
    points = pivots(series,"D")
    assert points[0].known=="2026-08-06 00:00"
    assert not list(scan(series[:5],points))
    one = list(scan(series[:6],pivots(series[:6],"D")))
    assert len(one)==1 and one[0][0].day=="2026-08-06" and one[0][1].level==95
    assert list(scan(series,points))==one
    # Старая поддержка пробита с закрытием ниже. Позднее возвращение не считается.
    series[5] = candle(6,106,93,94)
    assert not list(scan(series,pivots(series,"D")))


def test_week_needs_the_end_of_sunday_and_uses_real_weekend():
    seq = [dict(date=d,high=110,low=low,close=close) for d,low,close in (
        ("2026-08-24",94,103),("2026-08-28",93,104),("2026-08-30",89,106))]
    assert not list(bars(seq,"W","2026-08-28"))
    w, = bars(seq,"W","2026-08-30")
    assert (w.low,w.close,w.day)==(89,106,"2026-08-30")
    with pytest.raises(ValueError):
        list(bars(seq[::-1],"W","2026-08-30"))


@pytest.mark.parametrize("side",[-1,1])
def test_wave_is_a_geometric_candidate_without_using_future_fifth(side):
    def run(levels,low):
        def x(v):
            return D(str(v)) if side==1 else D(240)-D(str(v))
        points = [Pivot(side if i%2 else -side,24,str(i),str(i+2),x(v),None,None)
                  for i,v in enumerate(levels)]
        return fifth(points,points[3],x(low))
    assert run([120,110,115,90,97],89)
    assert run([120,110,120,90,97],89)  # Равенство 2 и 0 принято в TE.
    assert not run([120,110,121,90,97],89)
    assert not run([120,110,115,90,110],89)
    assert not run([150,100,101,99,99.2],90)
    assert not run([120,110,115,90,97],90)


def test_user_levels_and_archived_levels_are_distinct():
    sketch = candle(24,"83.99","81.38","83.09")
    raw = candle(24,"83.99","81.53","83.09")
    assert levels(sketch,1,D(".01"))==(D(84),D("81.36"))
    assert levels(raw,1,D(".01"))==(D(84),D("81.51"))
    assert levels(raw,-1,D(".01"))==(D("81.52"),D("84.01"))


def test_order_expires_or_waits_for_next_primary_session():
    assert not entry_window(["2022-03-24"],"2022-02-25","D")
    assert entry_window(["2026-08-28","2026-08-31","2026-09-01"],"2026-08-28","D")==["2026-08-31"]
    assert entry_window(["2026-08-31","2026-09-04","2026-09-07"],"2026-08-30","W")==["2026-08-31","2026-09-04"]


class Tape:
    def __init__(self,rows):
        self.data = rows

    def rows(self,symbol,d):
        return self.data[d]


def test_entry_is_on_the_next_available_minute_and_never_backfilled():
    day = "2026-08-25"
    bars = [("10:13",83.8,84.11,83.79,440260),("10:14",84.03,84.05,83.96,119510)]
    def execute(rows):
        return enter("GAZP",1,[day],Tape({day:rows}),D(84),D("81.36"),10,D(".01"))
    entry = execute(bars)
    assert (entry["hit"],entry["entry"])==(day+" 10:13",day+" 10:14")
    assert (entry["price"],entry["qty"])==(84.05,230)
    assert execute([bars[0]])["status"]=="Конец сессии"
    assert execute([bars[0],("10:14",86,86.5,85,10000),bars[1]])["status"]=="Нет исполнения"
    assert execute([("10:12",83,85,81,10000),*bars])["status"]=="Неясный порядок"
    assert execute([("10:12",83,83.5,81,10000),*bars])["status"]=="Отмена"


@pytest.mark.parametrize("side",[1,-1])
def test_initial_stop_checked_during_entry_minute_with_lag(side):
    d = "2026-08-25"
    t = dict(id="a",symbol="GAZP",side=side,qty=10,entry=d+" 10:13",frame="D",
             price=100,sl=100-3*side,entry_fee=0)
    daily = {d:dict(low=95,high=105,close=101)}
    tape = Tape({d:[("10:12",100,105,95,10000),("10:13",100,104,96,10000),
                    ("10:14",100-4*side,105,95,10000)]})
    result,changes = follow(t,[d],daily,{}, {},tape,True)
    assert not changes
    assert result["touched"]==d+" 10:13" and result["exit"]==d+" 10:14"
    assert result["reason"]=="SL" and result["r"]<-1


def test_trail_is_tightened_only_and_never_before_confirmation():
    days = ["2026-08-25","2026-08-26","2026-09-01","2026-09-02"]
    t = dict(id="a",symbol="GAZP",side=1,qty=10,entry=days[0]+" 10:00",frame="D",
             price=100,sl=97,entry_fee=0)
    daily = {d:dict(low=99,high=105,close=103) for d in days}
    pts = {(days[i],1):[Pivot(1,24,"2026-08-27",days[i]+" 00:00",D(n),None,None)]
           for i,n in [(2,99),(3,98)]}
    result,changes = follow(t,days,daily,pts,{},Tape({}),True)
    assert result["last"]==98.98
    assert len(changes)==1 and changes[0]["active"]=="2026-09-01"


def test_right_censored_positions_do_not_select_favourable_short_paths():
    row = dict(frame="W",side=1,day="2026-10-18",entry="2026-10-19 10:00",
               exit="2026-10-20 10:00",wave=False,net=-100,r=-1,pct=-2,complete=False)
    metric = next(q for q in summary([row]) if q["frame"]=="W" and q["side"]==0
                  and q["subset"]=="all" and q["period"]=="C")
    assert metric["filled"]==metric["closed"]==1
    assert metric["paired"]==0 and metric["mean_r"] is None


def test_intraday_stop_cannot_exit_earlier_than_the_confirmation():
    a,b = "2026-08-25","2026-08-28"
    t = dict(id="a",symbol="GAZP",side=1,qty=10,entry=a+" 10:14",frame="D",
             price=100,sl=96,entry_fee=0)
    day = {d:dict(low=98,high=104,close=102) for d in [a,b]}
    pts = {(b,1):[Pivot(1,4,a+" 09:00",b+" 10:00",D(101),None,None),
                  Pivot(1,4,a+" 11:00",b+" 11:00",D(99),None,None)]}
    bars = Tape({b:[("10:59",100,102,98,2000),("11:00",100,102,98,2000),
                    ("11:01",98.5,100,98,2000)]})
    out,moves = follow(t,[a,b],day,pts,{},bars,True,intraday=True)
    assert len(moves)==1 and moves[0]["active"]==b+" 11:00" and moves[0]["level"]==98.98
    assert out["touched"]==b+" 11:00" and out["exit"]==b+" 11:01"
