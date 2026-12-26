"""Окно графика, подписи волн и отказ от минутных интервалов."""
from datetime import datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from analysis.chart_history import display_window, monthly_from_daily, normalize_timeframe
from analysis.chart_overlay import alternation_note, point_labels, projected_leg, volume_note
from analysis.models import WaveCount
from web.app import app

client = TestClient(app)


def _count(pattern: str, prices: list[float], *, wave: str = "4", status: str = "developing") -> WaveCount:
    points = []
    for index, price in enumerate(prices):
        kind = "LOW" if index % 2 == 0 else "HIGH"
        points.append({"idx": index * 5, "price": price, "kind": kind, "timestamp": f"2024-01-{index+1:02d}"})
    return WaveCount(
        symbol="TEST",
        timeframe="D",
        degree="intermediate",
        pattern=pattern,
        status=status,
        direction="UP",
        points=points,
        current_wave=wave,
        current_wave_status=status,
    )


def test_minute_chart_is_rejected():
    with pytest.raises(ValueError, match="Минут"):
        normalize_timeframe("10M")
    response = client.get("/chart/SBER/data", params={"tf": "10M"})
    assert response.status_code == 400
    assert "Минут" in response.json()["detail"]


def test_display_window_does_not_replace_full_history():
    index = pd.date_range("2020-01-01", periods=800, freq="D")
    frame = pd.DataFrame({"close": range(800)}, index=index)
    shown = display_window(frame, "1y")
    assert len(shown) < len(frame)
    assert shown.index[0] >= frame.index[-1] - pd.DateOffset(years=1)
    assert len(display_window(frame, "all")) == len(frame)


def test_monthly_drops_unfinished_month():
    index = pd.to_datetime(["2024-01-31", "2024-02-15"])
    daily = pd.DataFrame(
        {"open": [1, 2], "high": [2, 3], "low": [1, 2], "close": [2, 3], "volume": [10, 10]},
        index=index,
    )
    monthly = monthly_from_daily(daily)
    assert len(monthly) == 1
    assert monthly.index[0].month == 1


def test_unfinished_month_uses_saved_daily_data_but_does_not_change_analysis():
    from analysis.chart_history import incomplete_month_for_display, display_turnover
    from analysis.chart_figure import build_figure

    index = pd.to_datetime(["2026-11-20", "2026-12-01", "2026-12-25", "2026-12-26", "2027-01-01"])
    daily = pd.DataFrame({"open":[100, 110, 108, 106, 150], "high":[105, 115, 111, 109, 160],
                          "low":[95, 105, 100, 102, 140], "close":[103, 108, 106, 107, 155],
                          "volume":[10, 20, 30, 40, 50], "value":[1000, 2000, 3000, 4000, 5000]}, index=index)
    history = monthly_from_daily(daily, cutoff=pd.Timestamp("2026-12-26 12:00"))
    before = history.copy(deep=True)
    partial = incomplete_month_for_display(daily, history, now=pd.Timestamp("2026-12-26 12:00"))
    assert partial == {"timestamp":pd.Timestamp("2026-12-31"), "open":110., "high":115., "low":100.,
                       "close":107., "volume":90., "value":9000., "last_day":"2026-12-26"}
    fig = build_figure("SBER", history, history, [], [], source="test", partial_month=partial,
                       turnover=display_turnover(history, "M", daily), open_bar=True)
    pd.testing.assert_frame_equal(history, before)
    assert len(fig.data[0].x) == len(history) + 1
    assert fig.data[0].close[-1] == 107
    assert next(trace for trace in fig.data if trace.name == "Оборот").y[-1] == 9000
    assert fig.layout.meta["partial_month"]["last_day"] == "2026-12-26"
    assert "Не участвует" in fig.data[0].text[-1]
    assert incomplete_month_for_display(daily, history, now=pd.Timestamp("2027-02-01")) is None


def test_missing_turnover_is_not_replaced_with_volume():
    from analysis.chart_history import incomplete_month_for_display, display_turnover

    index = pd.to_datetime(["2026-11-01", "2026-11-02", "2026-12-01"])
    daily = pd.DataFrame({"open":[10,10,10], "high":[11,11,11], "low":[9,9,9], "close":[10,10,10],
                          "volume":[5,5,5], "value":[100,None,None]}, index=index)
    history = monthly_from_daily(daily, cutoff=pd.Timestamp("2026-12-15"))
    assert pd.isna(display_turnover(history, "M", daily).iloc[-1])
    assert incomplete_month_for_display(daily, history, now=pd.Timestamp("2026-12-15"))["value"] is None


def test_historical_month_view_excludes_partial_and_keeps_analysis_slice(monkeypatch):
    from web.routers import charts

    index = pd.to_datetime(["2026-11-15", "2026-12-15"])
    daily = pd.DataFrame({"open":[10., 11.], "high":[12., 13.], "low":[9., 10.], "close":[11., 12.],
                          "volume":[5., 7.], "value":[100., 150.]}, index=index)
    history = monthly_from_daily(daily, cutoff=pd.Timestamp("2026-12-26"))
    monkeypatch.setattr(charts, "_read_stored", lambda *_: daily)
    monkeypatch.setattr(charts, "moscow_now", lambda: pd.Timestamp("2026-12-26 12:00"))
    monkeypatch.setattr(charts, "_cached_chains", lambda *args, **kwargs: [])
    monkeypatch.setattr(charts, "_screen_notes", lambda *args: {"screen_notes":[]})
    current = charts._chart_figure("SBER", history, "M", "5y", [], "MOEX ISS sqlite", candles_only=True)
    historical = charts._chart_figure("SBER", history, "M", "5y", [], "MOEX ISS sqlite", candles_only=True, as_of="2026-11-30")
    assert current["layout"]["meta"]["partial_month"]["last_day"] == "2026-12-15"
    assert historical["layout"]["meta"]["partial_month"] is None
    assert current["layout"]["meta"]["data_slice_id"] == historical["layout"]["meta"]["data_slice_id"]
    assert current["layout"]["meta"]["display_snapshot_id"] != historical["layout"]["meta"]["display_snapshot_id"]


def test_correction_labels_are_letters_and_impulse_projects_four_and_five():
    correction = _count("zigzag", [10, 16, 12], wave="C")
    assert point_labels(correction) == ["", "(A)", "(B)"]
    projected = projected_leg(correction)
    assert projected[0]["label"] == "C"
    impulse = _count("impulse", [10, 20, 14, 32])
    labels = point_labels(impulse)
    assert labels == ["", "(1)", "(2)", "(3)"]
    drawn = projected_leg(impulse)
    assert [item["label"] for item in drawn] == ["4", "5"]
    early = projected_leg(_count("impulse", [10, 20, 14], wave="3"))
    assert [item["label"] for item in early] == ["3", "4", "5"]
    assert "чередован" in alternation_note(impulse)


def test_low_labels_sit_below_the_swing():
    from analysis.chart_figure import swing_label_positions

    assert swing_label_positions([10.0, 16.0, 12.0]) == ["bottom center", "top center", "bottom center"]


@pytest.mark.parametrize("status,show_cancel", [("developing", True), ("complete", False)])
def test_completed_markup_has_no_cancel_line(status, show_cancel):
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame({"open": 100., "high": 110., "low": 90., "close": 100., "volume": 10.}, index=index)
    count = _count("impulse", [100., 110., 95.], wave="3", status=status)
    count.role = "primary"
    count.invalidation_price = 95.
    for point, stamp in zip(count.points, index[:3]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(frame.index.get_loc(stamp))
    figure = build_figure("SBER", frame, frame, [count], [], source="MOEX ISS sqlite")
    annotations = [str(item.text) for item in (figure.layout.annotations or [])]
    assert ("отмена" in annotations) is show_cancel


def test_display_window_keeps_candle_price_scale():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [250.0 + value for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 2 for value in close], "low": [value - 2 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    history = display.copy()
    count = _count("impulse", [96.5, 330.0, 219.0], wave="3")
    count.points[0]["timestamp"] = "2022-10-14"
    count.points[1]["timestamp"] = "2024-07-05"
    count.points[2]["timestamp"] = "2024-11-29"
    figure = build_figure("SBER", display, history, [count], [], source="MOEX ISS sqlite")
    low, high = figure.layout.yaxis.range
    assert low > 200
    assert high < 280
    assert figure.layout.meta["count_outside_window"] is True
    drawn = [trace for trace in figure.data if getattr(trace, "name", "") and "Основной" in str(trace.name)]
    assert drawn == []
    fib_prices = [float(trace.y[0]) for trace in figure.data if getattr(trace, "name", "") == "Фибоначчи" and getattr(trace, "y", None)]
    assert all(200 < price < 280 for price in fib_prices)


def test_far_projection_keeps_candle_scale_and_shows_edge_label():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [100.0 + value * 0.2 for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 1 for value in close], "low": [value - 1 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    count = _count("impulse", [100.0, 110.0, 102.0], wave="3")
    for point, stamp in zip(count.points, index[:3]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    figure = build_figure("SBER", display, display, [count], [], source="MOEX ISS sqlite")
    low, high = figure.layout.yaxis.range
    assert high < 116
    notes = [str(item.text) for item in (figure.layout.annotations or []) if str(getattr(item, "name", "") or "") == "Проекция"]
    assert any(text.startswith("(3) ·") for text in notes)


def test_fib_labels_sit_after_the_last_candle():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [250.0 + value for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 2 for value in close], "low": [value - 2 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    count = _count("impulse", [248.0, 262.0, 252.0], wave="3")
    for point, stamp in zip(count.points, index[:3]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    figure = build_figure("SBER", display, display, [count], [], source="MOEX ISS sqlite")
    labels = [
        item for item in (figure.layout.annotations or [])
        if str(getattr(item, "name", "") or "") == "Фибоначчи"
    ]
    assert labels
    last = pd.Timestamp(display.index[-1])
    assert all(pd.Timestamp(item.x) > last for item in labels)


@pytest.mark.parametrize("pattern,prices", [
    ("zigzag", [245.13, 288.86, 265.55, 300.98]),
    ("impulse", [245.13, 270.0, 260.0, 290.0, 275.0, 300.98]),
])
def test_completed_fib_measures_entire_orthodox_movement(pattern, prices):
    from analysis.chart_overlay import fibonacci_levels, fibonacci_measurement

    count = _count(pattern, prices, status="complete")
    measurement = fibonacci_measurement(count)
    assert (measurement["start"], measurement["end"]) == (245.13, 300.98)
    levels = {item["ratio"]: item["price"] for item in fibonacci_levels(count)}
    assert levels[0.382] == pytest.approx(279.6453)
    assert levels[0.5] == pytest.approx(273.055)
    assert levels[0.618] == pytest.approx(266.4647)


def test_developing_fib_identifies_wave_and_equal_endpoints_are_not_drawn():
    from analysis.chart_overlay import fibonacci_levels, fibonacci_measurement

    count = _count("impulse", [100, 120, 110, 140])
    measurement = fibonacci_measurement(count)
    assert (measurement["start"], measurement["end"]) == (110, 140)
    assert "Волна 3" in measurement["description"]
    assert fibonacci_levels(_count("zigzag", [100, 110, 105, 100], status="complete")) == []


def test_completed_downward_movement_retraces_upward():
    from analysis.chart_overlay import fibonacci_levels

    count = _count("impulse", [300, 280, 290, 270, 280, 250], status="complete")
    count.direction = "DOWN"
    levels = {item["ratio"]: item["price"] for item in fibonacci_levels(count)}
    assert levels[0] == 250
    assert levels[0.618] == pytest.approx(280.9)
    assert levels[1] == 300


def test_chart_fib_metadata_and_labels_identify_the_completed_movement():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame({"open": 275., "high": 310., "low": 240., "close": 275., "volume": 10.}, index=index)
    count = _count("zigzag", [245.13, 288.86, 265.55, 300.98], status="complete")
    count.role = "primary"
    for i, point in enumerate(count.points):
        point["idx"] = i
        point["timestamp"] = str(index[i])
    figure = build_figure("SBER", frame, frame, [count], [], source="MOEX ISS sqlite")
    measurement = figure.layout.meta["fib_measurement"]
    assert (measurement["start"], measurement["end"]) == (245.13, 300.98)
    labels = [str(item.text) for item in figure.layout.annotations if item.name == "Фибоначчи"]
    assert any("61,8% · 266,46" == text for text in labels)


def test_nearby_projection_stays_inside_price_scale():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [250.0 + value for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 12 for value in close], "low": [value - 12 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    count = _count("impulse", [248.0, 262.0, 252.0], wave="3")
    for point, stamp in zip(count.points, index[:3]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    figure = build_figure("SBER", display, display, [count], [], source="MOEX ISS sqlite")
    projection = next(trace for trace in figure.data if getattr(trace, "name", "") == "Проекция")
    low, high = figure.layout.yaxis.range
    assert min(projection.y) >= low
    assert max(projection.y) <= high


def test_combination_labels_mark_vertices():
    from analysis.chart_figure import _combination_labels

    labels = _combination_labels({
        "label": "W-X-Y",
        "legs": ["zigzag", "expanded_flat", "zigzag"],
        "points": [{"price": 1}] * 10,
    })
    assert labels[0] == "W"
    assert labels[3] == "X"
    assert labels[6] == "Y"
    assert labels[-1] == "Y"


def test_zero_volume_is_not_replaced():
    frame = pd.DataFrame({"volume": [0, 0, 0]})
    text = volume_note(_count("impulse", [1, 2, 1.5, 3, 2, 4], wave="5", status="complete"), frame)
    assert "value" in text


def test_wave_label_outside_window_stays_on_the_left_edge():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [250.0 + value for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 2 for value in close], "low": [value - 2 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    history = display.copy()
    count = _count("impulse", [240.0, 248.0, 262.0], wave="3")
    count.points[0]["timestamp"] = "2025-12-20"
    count.points[1]["timestamp"] = "2025-12-28"
    count.points[2]["timestamp"] = "2026-01-06"
    figure = build_figure("SBER", display, history, [count], [], source="MOEX ISS sqlite")
    assert figure.layout.meta["count_outside_window"] is True
    edge = [
        item for item in (figure.layout.annotations or [])
        if str(getattr(item, "name", "") or "") == "Основной сценарий" and str(item.text) == "(1)"
    ]
    assert edge
    assert pd.Timestamp(edge[0].x) == pd.Timestamp(figure.layout.xaxis.range[0])


def test_far_projection_line_stays_inside_price_scale():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    close = [100.0 + value * 0.2 for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 1 for value in close], "low": [value - 1 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    count = _count("impulse", [100.0, 110.0, 102.0], wave="3")
    for point, stamp in zip(count.points, index[:3]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    figure = build_figure("SBER", display, display, [count], [], source="MOEX ISS sqlite")
    low, high = figure.layout.yaxis.range
    projection = next(trace for trace in figure.data if getattr(trace, "name", "") == "Проекция")
    assert min(projection.y) >= low
    assert max(projection.y) <= high
    labels = [item for item in (figure.layout.annotations or []) if str(getattr(item, "name", "") or "") == "Проекция"]
    assert labels
    assert all(low <= float(item.y) <= high for item in labels)


def test_chart_page_is_dark_terminal():
    response = client.get("/chart/GAZP/view")
    assert response.status_code == 200
    page = response.text
    assert "Фибоначчи" in page
    assert "Зигзаг" in page
    assert "Другие варианты" in page
    assert "Проверить участок" in page
    assert "Канал" in page
    assert "/scan" in page
    assert 'href="/"' in page
    assert "Главная" in page
    assert "1 час" in page
    assert "10 мин" not in page
    assert "Объём" not in page or "show-fib" in page
    assert "Заявки не отправляются" in page
    assert "#0b1220" in page
    assert "/candles?" in page
    assert "/figure?" in page
    assert "normalizeChoice" in page
    assert "search.set('as_of'" in page or 'search.set("as_of"' in page
    assert "countView === 'combination'" in page
    assert "scenario-selection" in page
    assert "selectedScenario" in page
    script = client.get("/static/scenarios-ru.js")
    assert script.status_code == 200
    assert "@container (max-width:840px)" in script.text
    assert "container-type:inline-size" in script.text
    assert "Предыдущие волны" in page
    assert "previous_waves" in page
    assert 'id="zoom-in"' in page
    assert 'id="zoom-out"' in page
    assert 'id="chart-scroll"' in page
    assert 'id="wave-focus"' in page
    assert 'id="wave-summary"' in page
    assert "/static/chart-wave-focus.js" in page
    assert client.get("/static/chart-wave-focus.js").status_code == 200
    assert "applyChartView" in page
    assert "seriesList" in page
    assert "_inputArray" in page
    assert "display_bars" in page
    assert "Увеличить свечи" in page
    assert "Прокрутка графика" in page


def test_degree_follows_chart_timeframe():
    from analysis.chart_history import degree_for_timeframe
    from analysis.chart_overlay import degree_label

    assert degree_for_timeframe("W") == "primary"
    assert degree_for_timeframe("M") == "primary"
    assert degree_for_timeframe("D") == "intermediate"
    assert degree_for_timeframe("4H") == "minor"
    assert degree_for_timeframe("1H") == "minute"
    assert degree_label("3", "primary") == "[3]"
    assert degree_label("3", "intermediate") == "(3)"
    assert degree_label("3", "minor") == "3"
    assert degree_label("3", "minute") == "iii"


def test_prior_chain_connects_completed_waves_and_skips_combinations(monkeypatch):
    from analysis.wave_chain import prior_chain
    monkeypatch.setattr("analysis.te_checklist.evaluate_checklist", lambda _count: {"verdict": "open"})

    def wave(pattern, indexes, *, status="complete", score=0.5):
        return WaveCount(
            symbol="TEST",
            timeframe="D",
            degree="intermediate",
            pattern=pattern,
            status=status,
            direction="UP",
            score=score,
            points=[
                {"idx": idx, "price": 10.0 + offset, "timestamp": f"2026-01-{idx+1:02d}"}
                for offset, idx in enumerate(indexes)
            ],
            current_wave="C" if pattern != "impulse" else "5",
            current_wave_status=status,
        )

    current = wave("impulse", [12, 13, 14], status="developing")
    previous = wave("zigzag", [9, 10, 11, 12], score=0.4)
    older = wave("impulse", [4, 5, 6, 7, 8, 9], score=0.7)
    previous.points[-1]["price"] = current.points[0]["price"]
    older.points[-1]["price"] = previous.points[0]["price"]
    combo = wave("combination_candidate", [8, 9, 10, 11, 12], score=0.9)
    chain = prior_chain(current, [combo, previous, older])
    assert [item.pattern for item in chain] == ["zigzag", "impulse"]
    assert chain[0].points[-1]["idx"] == current.points[0]["idx"]


def test_figure_draws_previous_waves_and_higher_timeframe():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=16, freq="D")
    close = [100.0 + value for value in range(16)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 1 for value in close], "low": [value - 1 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    current = _count("impulse", [100.0, 110.0, 104.0], wave="3")
    for point, stamp in zip(current.points, index[8:11]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    previous = _count("zigzag", [96.0, 108.0, 99.0, 100.0], wave="C", status="complete")
    for point, stamp in zip(previous.points, index[4:8]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    higher = _count("impulse", [90.0, 120.0, 100.0], wave="3")
    higher.degree = "primary"
    higher.timeframe = "W"
    for point, stamp in zip(higher.points, index[2:5]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    figure = build_figure(
        "SBER", display, display, [current], [], source="MOEX ISS sqlite",
        prior=[[previous]], higher_count=higher,
    )
    names = [getattr(trace, "name", "") for trace in figure.data]
    assert "Предыдущие волны" in names
    assert "Старший таймфрейм" in names
    prior = next(trace for trace in figure.data if trace.name == "Предыдущие волны")
    assert list(prior.text) == ["", "(A)", "(B)", "(C)"]
    senior = next(trace for trace in figure.data if trace.name == "Старший таймфрейм")
    assert list(senior.text) == ["", "[1]", "[2]"]


def test_figure_keeps_prior_wave_that_starts_before_the_window():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-01-01", periods=16, freq="D")
    close = [100.0 + value for value in range(16)]
    history = pd.DataFrame(
        {"open": close, "high": [value + 1 for value in close], "low": [value - 1 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    display = history.iloc[8:]
    current = _count("impulse", [108.0, 112.0, 110.0], wave="2")
    for point, stamp in zip(current.points, index[8:11]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(history.index.get_loc(stamp))
    previous = _count("zigzag", [96.0, 108.0, 99.0, 108.0], wave="C", status="complete")
    for point, stamp in zip(previous.points, index[4:8]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(history.index.get_loc(stamp))
    previous.points[-1]["timestamp"] = str(index[8].date())
    previous.points[-1]["idx"] = int(history.index.get_loc(index[8]))
    figure = build_figure(
        "SBER", display, history, [current], [], source="MOEX ISS sqlite",
        prior=[[previous]],
    )
    prior = next(trace for trace in figure.data if trace.name == "Предыдущие волны")
    assert list(prior.text) == ["", "(A)", "(B)", "(C)"]
    assert pd.Timestamp(figure.layout.xaxis.range[0]) <= pd.Timestamp(index[4])


def test_figure_notes_higher_timeframe_when_its_points_are_outside_the_window():
    from analysis.chart_figure import build_figure

    index = pd.date_range("2026-06-01", periods=12, freq="D")
    close = [100.0 + value for value in range(12)]
    display = pd.DataFrame(
        {"open": close, "high": [value + 1 for value in close], "low": [value - 1 for value in close], "close": close, "volume": 10.0},
        index=index,
    )
    current = _count("impulse", [100.0, 110.0, 104.0], wave="2")
    current.timeframe = "4H"
    current.degree = "minor"
    for point, stamp in zip(current.points, index[6:9]):
        point["timestamp"] = str(stamp.date())
        point["idx"] = int(display.index.get_loc(stamp))
    higher = _count("impulse", [90.0, 120.0, 100.0], wave="3")
    higher.degree = "primary"
    higher.timeframe = "W"
    for point, stamp in zip(higher.points, pd.date_range("2024-01-01", periods=3, freq="D")):
        point["timestamp"] = str(stamp.date())
    figure = build_figure(
        "SBER", display, display, [current], [], source="MOEX ISS sqlite",
        higher_count=higher,
    )
    names = [getattr(trace, "name", "") for trace in figure.data]
    assert "Старший таймфрейм" not in names
    notes = [item.text for item in figure.layout.annotations if getattr(item, "name", "") == "Старший таймфрейм"]
    assert notes and "неделя" in notes[0] and "волна 3" in notes[0]
