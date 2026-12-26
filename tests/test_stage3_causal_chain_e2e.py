import numpy as np
import pandas as pd
import pytest
from analysis.causal_chain import analyze_asof


def test_main_and_chain_ignore_future_and_keep_weekends():
    index = pd.date_range("2026-09-01", periods=110, freq="D")
    close = 100 + np.sin(np.arange(110) / 4) * 5
    frame = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                          "close": close, "volume": 10.}, index=index)
    cutoff = index[89]
    assert any(index[:90].day_of_week >= 5)
    altered = frame.copy()
    altered.loc[index[90]:, "high"] += 1000
    kwargs = dict(available_through=cutoff, symbol="SBER", timeframe="D", degree="intermediate")
    first = analyze_asof(frame, **kwargs)
    second = analyze_asof(altered, **kwargs)
    assert first[0] and first[0][0].status != "unlabeled"
    assert [[x.to_dict() for x in group] for group in first] == [[x.to_dict() for x in group] for group in second]
    with pytest.raises(ValueError):
        analyze_asof(frame, extra_limit=2, **kwargs)


def test_weekly_context_uses_closed_week_and_ignores_future(monkeypatch):
    import analysis.causal_chain as module
    index = pd.date_range("2026-08-03", periods=145, freq="D")
    close = 100 + np.sin(np.arange(len(index)) / 4) * 5
    frame = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                          "close": close, "volume": 10.}, index=index)
    friday = pd.Timestamp("2026-12-18")
    sunday = pd.Timestamp("2026-12-20")
    captured = []
    real = module.prepare_search
    def capture(*args, **kwargs):
        captured.append(kwargs["htf_df"].copy())
        return real(*args, **kwargs)
    monkeypatch.setattr(module, "prepare_search", capture)
    args = dict(symbol="SBER", timeframe="D", degree="intermediate", weekly_context=True)
    original = analyze_asof(frame, available_through=friday, **args)
    changed = frame.copy()
    changed.loc[changed.index > friday, "high"] += 1000
    altered = analyze_asof(changed, available_through=friday, **args)
    assert captured[0].equals(captured[1])
    assert captured[0].index[-1] == pd.Timestamp("2026-12-13")
    assert [[c.to_dict() for c in part] for part in original] == [[c.to_dict() for c in part] for part in altered]
    analyze_asof(frame, available_through=sunday, **args)
    assert captured[-1].index[-1] == sunday
    assert captured[-1].iloc[-1]["volume"] == 70.
    assert captured[-1].iloc[-1]["high"] == frame.loc["2026-12-14":"2026-12-20", "high"].max()
    with pytest.raises(ValueError):
        analyze_asof(frame, available_through=friday, symbol="SBER", timeframe="1H", degree="minute", weekly_context=True)


def test_weekly_model_reaches_context_scoring(monkeypatch):
    import analysis.count_engine as engine
    import analysis.mtf as mtf
    from analysis.models import WaveCount
    index = pd.date_range("2026-08-03", periods=140, freq="D")
    close = 100 + np.sin(np.arange(len(index)) / 4) * 5
    frame = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                          "close": close, "volume": 10.}, index=index)
    parent = WaveCount("SBER", "W", "primary", "impulse", "developing", "UP")
    captured = []
    monkeypatch.setattr(engine, "_htf_primary", lambda *a, **kw: parent)
    monkeypatch.setattr(mtf, "htf_alignment", lambda child, htf: captured.append(htf) or None)
    counts, _chain = analyze_asof(frame, available_through=index[-1], symbol="SBER", timeframe="D",
                                  degree="intermediate", weekly_context=True)
    assert counts and counts[0].status != "unlabeled"
    assert captured and all(item is parent for item in captured)


def test_weekly_context_does_not_invent_holiday_or_weekend_bars():
    from analysis.market_periods import calendar_weeks
    days = pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-17", "2026-12-18"])
    frame = pd.DataFrame({"open": 10., "high": 11., "low": 9., "close": 10., "volume": 10.}, index=days)
    assert calendar_weeks(frame).empty
    weekly = calendar_weeks(frame, cutoff=pd.Timestamp("2026-12-21"))
    assert len(weekly) == 1
    assert weekly.iloc[0]["volume"] == 40.


def test_explicit_monday_closes_friday_week_without_inventing_weekend(monkeypatch):
    import analysis.count_engine as engine
    index = pd.bdate_range("2026-06-01", "2026-12-23").difference(pd.DatetimeIndex(["2026-12-16"]))
    close = 100 + np.sin(np.arange(len(index)) / 4) * 5
    frame = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                          "close": close, "volume": 10.}, index=index)
    received = []
    monkeypatch.setattr(engine, "_htf_primary", lambda weekly, *a, **kw: received.append(weekly.copy()) or None)
    args = dict(available_through=pd.Timestamp("2026-12-18"), symbol="SBER", timeframe="D",
                degree="intermediate", weekly_context=True)
    analyze_asof(frame, observed_at="2026-12-20 23:59", **args)
    assert received[-1].index[-1] == pd.Timestamp("2026-12-13")
    monday = analyze_asof(frame, observed_at="2026-12-21 00:00", **args)
    assert received[-1].index[-1] == pd.Timestamp("2026-12-20")
    assert received[-1].iloc[-1]["volume"] == 40.
    changed = frame.copy()
    changed.loc[pd.Timestamp("2026-12-21"), "high"] += 1000
    repeated = analyze_asof(changed, observed_at="2026-12-21 00:00", **args)
    assert [[c.to_dict() for c in part] for part in monday] == [[c.to_dict() for c in part] for part in repeated]
    with pytest.raises(ValueError, match="более поздняя"):
        analyze_asof(frame, observed_at="2026-12-22 00:00", **args)
    with pytest.raises(ValueError, match="ещё не закрыта"):
        analyze_asof(frame, observed_at="2026-12-18 12:00", **args)
    weekend = frame.loc[[pd.Timestamp("2026-12-18")]].copy()
    weekend.index = pd.DatetimeIndex(["2026-12-20"])
    with_weekend = pd.concat([frame, weekend]).sort_index()
    with pytest.raises(ValueError, match="более поздняя"):
        analyze_asof(with_weekend, observed_at="2026-12-21 00:00", **args)
