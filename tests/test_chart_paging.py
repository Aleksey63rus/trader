"""Длинное окно можно пройти целиком, не обрезая историю анализа."""
import pandas as pd
from fastapi.testclient import TestClient

from analysis.chart_history import DISPLAY_PAGE_BARS, display_page, display_window


def hourly_frame(count=4501):
    index = pd.date_range("2026-01-01", periods=count, freq="h")
    return pd.DataFrame({"open": 100., "high": 102., "low": 99., "close": 101., "volume": 5.}, index=index)


def test_pages_cover_selected_period_once_without_gaps_or_duplicate_candles():
    frame = hourly_frame()
    count = (len(frame) + DISPLAY_PAGE_BARS - 1) // DISPLAY_PAGE_BARS
    pages = [display_page(frame, "5y", number) for number in range(count)]
    assert all(len(part) <= DISPLAY_PAGE_BARS for part, _info in pages)
    assert all(info["pages"] == count for _part, info in pages)
    assert pages[0][1]["has_older"] and not pages[0][1]["has_newer"]
    assert pages[-1][1]["has_newer"] and not pages[-1][1]["has_older"]
    combined = pd.concat([part for part, _info in reversed(pages)])
    pd.testing.assert_frame_equal(combined, display_window(frame, "5y"))
    assert display_page(frame, "5y", 999)[1]["page"] == count - 1


def test_api_serves_bounded_chart_pages_but_analyzes_the_full_same_history(monkeypatch):
    from web.app import app
    from web.routers import charts

    frame = hourly_frame()
    monkeypatch.setattr(charts, "_load", lambda *_args: (frame, "1H"))
    monkeypatch.setattr(charts, "analyze_chart", lambda *_args: ([], None, [], None))
    monkeypatch.setattr(charts, "_higher_markup", lambda *_args: (None, []))
    monkeypatch.setattr(charts, "find_swings", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(charts, "find_swings_stable", lambda *_args, **_kwargs: [])
    client = TestClient(app)
    first = client.get("/chart/SBER/candles", params={"tf": "1H", "period": "5y", "page": 0}).json()
    second = client.get("/chart/SBER/candles", params={"tf": "1H", "period": "5y", "page": 1}).json()
    analysis = client.get("/chart/SBER/analysis", params={"tf": "1H", "period": "5y", "page": 1}).json()
    assert len(first["data"][0]["x"]) <= DISPLAY_PAGE_BARS
    assert len(second["data"][0]["x"]) <= DISPLAY_PAGE_BARS
    assert first["layout"]["meta"]["window_page"]["page"] == 0
    assert second["layout"]["meta"]["window_page"]["page"] == 1
    assert first["data"][0]["x"][0] > second["data"][0]["x"][-1]
    assert analysis["analysis_bars"] == len(frame)
    assert analysis["display_bars"] == len(second["data"][0]["x"])
    assert analysis["data_slice_id"] == first["layout"]["meta"]["data_slice_id"]
    assert analysis["window_page"] == second["layout"]["meta"]["window_page"]
    assert any("полной доступной истории" in note for note in analysis["screen_notes"])


def test_old_wave_context_cannot_expand_the_picture_without_limit():
    from analysis.chart_figure import build_figure
    from analysis.models import WaveCount

    frame = hourly_frame(2200)
    current = WaveCount("X5", "1H", "minor", "impulse", "developing", "UP")
    current.points = [{"idx": 1500, "price": 100., "timestamp": str(frame.index[1500])},
                      {"idx": 1800, "price": 101., "timestamp": str(frame.index[1800])}]
    prior = WaveCount("X5", "1H", "minor", "zigzag", "complete", "UP")
    prior.points = [{"idx": 0, "price": 100., "timestamp": str(frame.index[0])},
                    {"idx": 1500, "price": 101., "timestamp": str(frame.index[1500])}]
    figure = build_figure("X5", frame.iloc[1500:], frame, [current], [], source="test",
                          prior=[[prior]], max_display_bars=DISPLAY_PAGE_BARS)
    assert len(figure.data[0].x) <= DISPLAY_PAGE_BARS
    assert list(figure.data[0].x)[-1] == frame.index[-1]


def test_candle_view_does_not_wait_for_zigzag_calculation(monkeypatch):
    from web.app import app
    from web.routers import charts

    frame = hourly_frame(30)
    monkeypatch.setattr(charts, "_load", lambda *_args: (frame, "1H"))

    def unfinished(*_args, **_kwargs):
        raise AssertionError("Свечи должны открываться до дополнительного волнового разбора")

    monkeypatch.setattr(charts, "find_swings_stable", unfinished)
    result = TestClient(app).get("/chart/SBER/candles", params={"tf": "1H", "period": "5y"})
    assert result.status_code == 200
    assert len(result.json()["data"][0]["x"]) == len(frame)
