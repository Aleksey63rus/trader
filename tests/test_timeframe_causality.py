"""Старший период не использует цены, неизвестные на момент младшей свечи."""
from types import SimpleNamespace

import pandas as pd
import pytest

from web.routers import charts


def _candles(index):
    return pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1.}, index=index)


@pytest.mark.parametrize("timeframe", ["1H", "2H", "4H", "8H"])
def test_intraday_weekly_context_never_reads_unclosed_daily_candle(monkeypatch, timeframe):
    daily = _candles(pd.bdate_range("2026-12-07", "2026-12-18"))
    intraday = _candles(pd.to_datetime(["2026-12-18 10:00:00"]))
    monkeypatch.setattr(charts, "load_chart_frame", lambda _symbol, _tf: daily)
    before = charts._higher_timeframe("TEST", timeframe, intraday)
    assert before.index[-1] == pd.Timestamp("2026-12-13")
    daily.loc["2026-12-18", ["high", "close"]] = [501., 500.]
    after = charts._higher_timeframe("TEST", timeframe, intraday)
    pd.testing.assert_frame_equal(before, after)


def test_four_hour_comparison_includes_all_bars_of_daily_candle(monkeypatch):
    daily = _candles(pd.to_datetime(["2026-12-18"]))
    hourly = _candles(pd.to_datetime(["2026-12-17 18:00", "2026-12-18 10:00",
                                      "2026-12-18 18:00", "2026-12-19 10:00"]))
    captured = {}
    monkeypatch.setattr(charts, "load_chart_frame", lambda _symbol, _tf, **_kwargs: hourly.loc[:"2026-12-18 23:59:59"])
    def analyze(_symbol, frame, _timeframe):
        captured["frame"] = frame
        return [], None
    monkeypatch.setattr(charts, "analyze_history", analyze)
    charts._nest_4h("TEST", daily, None)
    assert captured["frame"].index[-1] == pd.Timestamp("2026-12-18 18:00")


def test_four_hour_comparison_rebuilds_only_candles_closed_by_end_of_day(monkeypatch):
    from analysis import chart_history

    daily = _candles(pd.to_datetime(["2026-12-18"]))
    hourly = _candles(pd.to_datetime(["2026-12-18 20:30", "2026-12-18 21:30",
                                      "2026-12-18 22:30", "2026-12-18 23:30"]))
    hourly.loc["2026-12-18 23:30", ["high", "close"]] = [501., 500.]
    monkeypatch.setattr(chart_history, "_read_stored", lambda *_args: hourly)
    captured = {}

    def analyze(_symbol, frame, _timeframe):
        captured["frame"] = frame
        return [], None

    monkeypatch.setattr(charts, "analyze_history", analyze)
    charts._nest_4h("TEST", daily, None)
    rebuilt = captured["frame"]
    assert len(rebuilt) == 1
    assert rebuilt["source_hours"].iloc[0] == 3
    assert rebuilt["confirmed_at"].iloc[0] == pd.Timestamp("2026-12-19 00:00")
    assert rebuilt["high"].iloc[0] == 101.


@pytest.mark.parametrize(
    ("primary", "expected"),
    [
        (None, "Сравнить с дневным счётом пока нельзя"),
        (SimpleNamespace(status="unlabeled", direction="UP"), "Сравнить с дневным счётом пока нельзя"),
        (SimpleNamespace(status="forming", direction="UP", points=[]), "Направление совпадает"),
        (SimpleNamespace(status="forming", direction="DOWN", points=[]), "Направление не совпадает"),
    ],
)
def test_four_hour_note_distinguishes_direction_from_nesting(monkeypatch, primary, expected):
    daily = _candles(pd.to_datetime(["2026-12-18"]))
    hourly = _candles(pd.to_datetime(["2026-12-18 10:00"]))
    nested = SimpleNamespace(role="primary", status="forming", direction="UP", pattern="impulse", current_wave="3", points=[])
    monkeypatch.setattr(charts, "load_chart_frame", lambda _symbol, _tf, **_kwargs: hourly)
    monkeypatch.setattr(charts, "analyze_history", lambda _symbol, _frame, _tf: ([nested], None))
    note = charts._nest_4h("TEST", daily, primary)
    assert expected in note
    assert "не подтверждает вложенность волн" in note
    assert "Короткие завершённые части сессий сохранены" in note


def test_four_hour_role_can_match_a_daily_correction_in_opposite_direction(monkeypatch):
    from analysis.models import WaveCount
    daily = _candles(pd.to_datetime(["2026-12-18"]))
    hourly = _candles(pd.to_datetime(["2026-12-18 10:00"]))
    parent = WaveCount("TEST", "D", "intermediate", "impulse", "developing", "UP", current_wave="2")
    parent.points = [{"timestamp": "2026-12-01", "price": 100},
                     {"timestamp": "2026-12-10", "price": 120}]
    child = WaveCount("TEST", "4H", "minor", "impulse", "developing", "DOWN", current_wave="3")
    child.role = "primary"
    child.points = [{"timestamp": "2026-12-11", "price": 119},
                    {"timestamp": "2026-12-18", "price": 110}]
    monkeypatch.setattr(charts, "load_chart_frame", lambda _symbol, _tf, **_kwargs: hourly)
    monkeypatch.setattr(charts, "analyze_history", lambda _symbol, _frame, _tf: ([child], None))
    note = charts._nest_4h("TEST", daily, parent)
    assert "Направление не совпадает" in note
    assert "по упрощённой проверке даты и роли дневной волны модели совместимы" in note.lower()
    assert "внутренняя структура полностью не проверена" in note


@pytest.mark.parametrize("timeframe", ["2H", "4H"])
def test_chart_discloses_partial_hour_groups(timeframe):
    frame = _candles(pd.to_datetime(["2026-12-18 10:00"]))
    notes = charts._screen_notes("SBER", frame, timeframe)["screen_notes"]
    assert any("Короткие завершённые части сессий сохранены" in note for note in notes)
