"""Сессии, выходные и причинность новых производных периодов."""
import pandas as pd
import pytest

from analysis.chart_history import load_chart_frame
from analysis.market_periods import aggregate_hours, calendar_weeks, closed_daily


def candles(times):
    index = pd.to_datetime(times)
    values = list(range(1, len(index) + 1))
    return pd.DataFrame({"open": values, "high": [v + 1 for v in values],
                         "low": [v - 0.5 for v in values], "close": values,
                         "volume": values, "value": values, "source": "ISS"}, index=index)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_every_closed_hour_is_used_once_without_crossing_gaps_or_days(size):
    frame = candles(["2026-12-18 06:00", "2026-12-18 07:00", "2026-12-18 08:00",
                     "2026-12-18 10:00", "2026-12-18 11:00", "2026-12-18 12:00",
                     "2026-12-19 09:00", "2026-12-19 10:00"])
    frame.loc[pd.Timestamp("2026-12-18 11:00"), "source"] = "Finam"
    groups = aggregate_hours(frame, size, cutoff=pd.Timestamp("2026-12-20"))
    assert groups.source_hours.sum() == len(frame)
    assert groups.volume.sum() == frame.volume.sum()
    assert all(row.period_end.date() == (stamp + pd.Timedelta(hours=int(row.source_hours))).date()
               for stamp, row in groups.iterrows())
    assert any("Finam" in source for source in groups.source)
    assert groups.iloc[-1].name.date().isoformat() == "2026-12-19"


def test_short_group_waits_for_gap_to_be_observed_or_day_to_end():
    frame = candles(["2026-12-18 10:00", "2026-12-18 11:00", "2026-12-18 14:00"])
    assert aggregate_hours(frame, 4, cutoff=pd.Timestamp("2026-12-18 14:30")).empty
    after_gap = aggregate_hours(frame, 4, cutoff=pd.Timestamp("2026-12-18 15:00"))
    assert after_gap.index.tolist() == [pd.Timestamp("2026-12-18 10:00")]
    assert after_gap.iloc[0].source_hours == 2
    assert after_gap.iloc[0].confirmed_at == pd.Timestamp("2026-12-18 15:00")
    end_of_day = aggregate_hours(frame, 4, cutoff=pd.Timestamp("2026-12-19"))
    assert end_of_day.source_hours.tolist() == [2, 1]


def test_older_asof_does_not_use_later_hour_prices(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods
    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-12-20"))
    times = pd.date_range("2026-12-18 06:00", periods=10, freq="h")
    frame = candles(times)
    monkeypatch.setattr(chart_history, "_read_stored", lambda _symbol, _tf: frame)
    before = load_chart_frame("TEST", "4H", as_of="2026-12-18T12:00")
    frame.loc["2026-12-18 12:00":, "high"] = 10000
    after = load_chart_frame("TEST", "4H", as_of="2026-12-18T12:00")
    pd.testing.assert_frame_equal(before, after)
    assert before.index.tolist() == [pd.Timestamp("2026-12-18 06:00")]
    assert before.iloc[0].period_end == pd.Timestamp("2026-12-18 10:00")


def test_8h_weekend_prefix_is_unchanged_by_future_sunday_prices():
    friday = pd.date_range("2026-12-18 10:00", periods=8, freq="h")
    saturday = pd.date_range("2026-12-19 09:00", periods=8, freq="h")
    sunday = pd.date_range("2026-12-20 09:00", periods=8, freq="h")
    source = candles(friday.append(saturday).append(sunday))
    cutoff = pd.Timestamp("2026-12-20 00:00")
    before = aggregate_hours(source, 8, cutoff=cutoff)
    changed = source.copy()
    changed.loc[sunday, ["open", "high", "low", "close", "volume"]] *= 3
    after = aggregate_hours(changed, 8, cutoff=cutoff)
    pd.testing.assert_frame_equal(before, after)
    assert before.index.tolist() == [friday[0], saturday[0]]
    assert before.iloc[-1].source_hours == 8


def test_future_duplicate_hour_cannot_change_earlier_aggregation():
    frame = candles(pd.date_range("2026-12-18 06:00", periods=6, freq="h"))
    cutoff = pd.Timestamp("2026-12-18 10:00")
    before = aggregate_hours(frame, 4, cutoff=cutoff)
    future_duplicate = candles(["2026-12-18 11:00"])
    after = aggregate_hours(pd.concat([frame, future_duplicate]), 4, cutoff=cutoff)
    pd.testing.assert_frame_equal(before, after)


def test_calendar_week_keeps_weekend_in_the_preceding_week():
    frame = candles(["2026-12-11", "2026-12-12", "2026-12-13", "2026-12-14"])
    partial = calendar_weeks(frame.iloc[:2])
    assert partial.empty
    weekly = calendar_weeks(frame)
    assert weekly.index.tolist() == [pd.Timestamp("2026-12-13")]
    assert weekly.iloc[0].open == 1 and weekly.iloc[0].close == 3
    assert weekly.iloc[0].volume == 6


def test_week_without_sunday_trade_closes_when_next_week_is_known():
    frame = candles(["2026-12-11", "2026-12-14"])
    assert calendar_weeks(frame.iloc[:1]).empty
    weekly = calendar_weeks(frame)
    assert weekly.index.tolist() == [pd.Timestamp("2026-12-13")]
    assert weekly.iloc[0].close == 1


def test_week_ends_on_a_closed_sunday_without_inventing_weekend_bars():
    frame = candles(["2026-11-27"])
    assert calendar_weeks(frame, cutoff=pd.Timestamp("2026-11-29 23:59")).empty
    result = calendar_weeks(frame, cutoff=pd.Timestamp("2026-11-30 00:00"))
    assert result.index.tolist() == [pd.Timestamp("2026-11-29")]
    assert result.iloc[0].open == result.iloc[0].close == 1
    assert result.iloc[0].volume == 1


def test_empty_week_does_not_generate_a_synthetic_candle():
    frame = candles(["2026-01-02", "2026-01-12"])
    result = calendar_weeks(frame)
    assert result.index.tolist() == [pd.Timestamp("2026-01-04")]
    assert result.iloc[0].volume == 1


def test_weekly_view_asof_sunday_with_no_weekend_trades(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods
    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-12-20"))
    frame = candles(["2026-11-27", "2026-11-30"])
    monkeypatch.setattr(chart_history, "_read_stored", lambda _symbol, _tf: frame)
    result = load_chart_frame("TEST", "W", as_of="2026-11-29")
    assert result.index.tolist() == [pd.Timestamp("2026-11-29")]
    assert result.iloc[0].volume == 1


def test_month_end_without_a_trade_does_not_delay_monthly_candle(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods
    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-12-20"))
    frame = candles(["2026-01-30", "2026-02-02"])
    monkeypatch.setattr(chart_history, "_read_stored", lambda _symbol, _tf: frame)
    monkeypatch.setattr(chart_history, "load_evidence", lambda: {})
    monkeypatch.setattr(chart_history, "session_for", lambda *_args: {"status": "closed"})
    result = load_chart_frame("TEST", "M", as_of="2026-01-31")
    assert result.index.tolist() == [pd.Timestamp("2026-01-31")]
    assert result.iloc[0].volume == 1


def test_latest_week_closes_only_after_confirmed_closed_days(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods

    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-11-30 12:00"))
    frame = candles(["2026-11-20", "2026-11-27"])
    monkeypatch.setattr(chart_history, "_read_stored", lambda *_args: frame)
    monkeypatch.setattr(chart_history, "load_evidence", lambda: {})
    status = {"value": "closed"}
    seen = []

    def session(_evidence, market, day):
        seen.append((market, str(day)))
        return {"status": status["value"]}

    monkeypatch.setattr(chart_history, "session_for", session)
    closed = load_chart_frame("SBER", "W")
    assert closed.index[-1] == pd.Timestamp("2026-11-29")
    assert closed.iloc[-1].volume == frame.iloc[-1].volume
    assert seen == [("stock", "2026-11-28"), ("stock", "2026-11-29")]
    assert "source_tail_warning" not in closed.attrs

    for state in ("open", "unknown", "conflict"):
        status["value"] = state
        result = load_chart_frame("SBER", "W")
        assert result.index[-1] == pd.Timestamp("2026-11-22")
        assert "полнота данных не подтверждена" in result.attrs["source_tail_warning"]


def test_closed_tail_uses_each_market_and_never_reads_future_bars(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods

    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-11-30 12:00"))
    base = candles(["2026-11-20", "2026-11-27"])
    current = {"frame": base}
    monkeypatch.setattr(chart_history, "_read_stored", lambda *_args: current["frame"])
    monkeypatch.setattr(chart_history, "load_evidence", lambda: {})
    seen = []

    def session(_evidence, market, _day):
        seen.append(market)
        return {"status": "closed" if market == "stock" else "unknown"}

    monkeypatch.setattr(chart_history, "session_for", session)
    without_future = load_chart_frame("SBER", "W", as_of="2026-11-29")
    current["frame"] = pd.concat([base, candles(["2026-11-30"])])
    with_future = load_chart_frame("SBER", "W", as_of="2026-11-29")
    pd.testing.assert_frame_equal(without_future, with_future)
    assert with_future.index[-1] == pd.Timestamp("2026-11-29")
    index_week = load_chart_frame("IMOEX2", "W", as_of="2026-11-29")
    futures_week = load_chart_frame("IMOEXF", "W", as_of="2026-11-29")
    assert index_week.index[-1] == futures_week.index[-1] == pd.Timestamp("2026-11-22")
    assert "index" in seen and "futures" in seen
    assert "source_tail_warning" in index_week.attrs


def test_latest_month_closes_when_month_end_is_confirmed_closed(monkeypatch):
    import analysis.chart_history as chart_history
    import analysis.market_periods as market_periods

    monkeypatch.setattr(market_periods, "moscow_now", lambda: pd.Timestamp("2026-02-02 12:00"))
    frame = candles(["2026-01-30"])
    monkeypatch.setattr(chart_history, "_read_stored", lambda *_args: frame)
    monkeypatch.setattr(chart_history, "load_evidence", lambda: {})
    monkeypatch.setattr(chart_history, "session_for", lambda *_args: {"status": "closed"})
    result = load_chart_frame("SBER", "M", as_of="2026-01-31")
    assert result.index.tolist() == [pd.Timestamp("2026-01-31")]
    assert result.iloc[0].volume == frame.iloc[0].volume


def test_current_daily_bar_does_not_close_before_midnight():
    frame = candles(["2026-12-19", "2026-12-20"])
    before = closed_daily(frame, as_of="2026-12-20", now=pd.Timestamp("2026-12-20 12:00"))
    assert before.index.tolist() == [pd.Timestamp("2026-12-19")]
    after = closed_daily(frame, as_of="2026-12-20", now=pd.Timestamp("2026-12-21"))
    assert after.index.tolist() == frame.index.tolist()


def test_weekly_bar_keeps_warning_about_bad_daily_prices():
    frame = candles(["2026-12-11", "2026-12-12", "2026-12-13"])
    frame.loc["2026-12-12", "high"] = 0
    weekly = calendar_weeks(frame)
    assert weekly.iloc[0].bad_source_bars == 1


def test_overlapping_hourly_source_is_rejected():
    frame = candles(["2026-12-18 09:00", "2026-12-18 09:30"])
    with pytest.raises(ValueError, match="перекрываются"):
        aggregate_hours(frame, 4, cutoff=pd.Timestamp("2026-12-19"))


def test_scenario_remains_open_during_days_without_candles():
    from analysis.scenario_timeline import _event_without_deadline
    frame = pd.DataFrame({"open": [100., 101.], "high": [101., 106.],
                          "low": [99., 100.], "close": [100., 105.]},
                         index=pd.to_datetime(["2026-11-27", "2026-11-30"]))
    def evaluate(rows):
        return _event_without_deadline(rows.open.to_numpy(), rows.high.to_numpy(), rows.low.to_numpy(),
                                       0, "UP", 105., 90., "strict")
    assert evaluate(frame.iloc[:1]) == ("pending", None)
    assert evaluate(frame) == ("target_first", 1)
