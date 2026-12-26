"""Пояснения счёта, устойчивый ATR и разбор комбинаций."""
import pandas as pd

from analysis.atr_stable import calc_atr_stable
from analysis.chart_review import discriminator_note, rank_reason, stability_note
from analysis.combination_te import classify_window, combination_allowed
from analysis.indicators import calc_atr
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from fastapi.testclient import TestClient
from web.app import app

client = TestClient(app)


def _count(pattern: str, score: float, rules: int) -> WaveCount:
    return WaveCount(
        symbol="TEST",
        timeframe="D",
        degree="intermediate",
        pattern=pattern,
        status="developing",
        direction="UP",
        role="primary",
        score=score,
        points=[{"idx": 1, "price": 10.0}, {"idx": 4, "price": 12.0}],
        rule_results=[{"rule": "r", "result": "PASS"}] * rules,
        current_wave="3",
    )


def _swing(idx: int, price: float, kind: str) -> SwingPoint:
    return SwingPoint(idx=idx, timestamp=f"2024-01-{idx+1:02d}", price=price, kind=kind, confirmed_idx=idx + 1)


def test_rank_reason_is_not_a_probability():
    text = rank_reason(_count("impulse", 0.8, 4), _count("triangle", 0.4, 2))
    assert "вероятностью" in text
    assert "балл" in text


def test_rank_reason_names_later_confirmed_point():
    primary = _count("leading_diagonal", 0.4, 3)
    alternate = _count("impulse", 0.8, 4)
    primary.points = [{"idx": 1, "price": 10.0}, {"idx": 8, "price": 12.0}]
    text = rank_reason(primary, alternate)
    assert "более поздней подтверждённой точке" in text
    assert "вероятностью" in text


def test_stability_detects_same_count():
    current = _count("impulse", 0.8, 4)
    previous = _count("impulse", 0.7, 3)
    assert "держится" in stability_note(current, previous)


def test_stable_atr_caps_one_spike():
    close = [100.0] * 30
    high = [101.0] * 29 + [140.0]
    low = [99.0] * 29 + [90.0]
    frame = pd.DataFrame({"high": high, "low": low, "close": close})
    raw = float(calc_atr(frame, 14).iloc[-1])
    stable = float(calc_atr_stable(frame, 14).iloc[-1])
    assert stable < raw


def test_double_three_with_later_swings_stays_developing(monkeypatch):
    from analysis import combination_te

    swings = [_swing(i, 10 + i, "LOW" if i % 2 == 0 else "HIGH") for i in range(12)]

    def fake(_swings, start):
        return {0: ("expanded_flat", 3), 3: ("zigzag", 6), 6: ("expanded_flat", 9)}.get(start)

    monkeypatch.setattr(combination_te, "_try_leg", fake)
    item = classify_window(swings)
    assert item is not None
    assert item["pattern"] == "double_three"
    assert item["status"] == "developing"


def test_invalid_triple_is_not_published_as_complete_double(monkeypatch):
    from analysis import combination_te

    swings = [_swing(i, 10 + i, "LOW" if i % 2 == 0 else "HIGH") for i in range(14)]

    def fake(_swings, start):
        return {
            0: ("expanded_flat", 3),
            3: ("zigzag", 6),
            6: ("expanded_flat", 9),
            9: ("zigzag", 11),
            11: ("zigzag", 13),
        }.get(start)

    monkeypatch.setattr(combination_te, "_try_leg", fake)
    assert classify_window(swings) is None


def test_two_zigzags_are_not_a_double_three():
    # Грубая цепочка сама по себе класс не подтверждает: нужны завершённые звенья.
    swings = [_swing(i, 10 + (i % 2), "LOW" if i % 2 == 0 else "HIGH") for i in range(8)]
    assert classify_window(swings) is None
    assert combination_allowed(["expanded_flat", "zigzag", "zigzag"]) is False
    assert combination_allowed(["expanded_flat", "zigzag", "triangle"]) is True
    assert combination_allowed(["triangle", "zigzag", "expanded_flat"]) is False


def test_parallel_readings_stay_on_early_waves():
    from analysis.chart_review import parallel_readings

    impulse = _count("impulse", 0.8, 4)
    impulse.current_wave = "3"
    zigzag = _count("zigzag", 0.5, 2)
    zigzag.current_wave = "C"
    assert parallel_readings([impulse, zigzag]) == []
    impulse.current_wave = "2"
    zigzag.current_wave = "B"
    text = " ".join(parallel_readings([impulse, zigzag]))
    assert "1–2" in text
    assert "A–B" in text


def test_discriminator_requires_overlap():
    impulse = _count("impulse", 0.8, 4)
    diagonal = _count("ending_diagonal", 0.5, 3)
    triangle = _count("triangle", 0.4, 2)
    text = discriminator_note([impulse, diagonal, triangle], impulse)
    assert "мягкая модель" in text


def test_scan_page_lists_review():
    response = client.get("/scan")
    assert response.status_code == 200
    assert "Обзор SBER, GAZP и IMOEX2" in response.text
    assert "/chart/SBER/view" in response.text
    assert "readScan(tr.dataset.symbol, 1)" in response.text
    assert "nest=" in response.text
    assert "/api/instruments" in response.text
    assert "/chart/GAZP/view" not in response.text


def test_invalid_chart_symbol_is_rejected():
    response = client.get("/chart/SBER.sqlite/candles", params={"tf": "D", "period": "1y"})
    assert response.status_code == 400
    assert "код" in response.json()["detail"].lower()


def test_date_only_as_of_keeps_same_day_intraday_bars():
    response = client.get("/chart/SBER/candles", params={"tf": "4H", "period": "1m", "as_of": "2026-12-18"})
    assert response.status_code == 200
    payload = response.json()
    last = str(payload["data"][0]["x"][-1])
    assert last.startswith("2026-12-18")
    assert payload["layout"]["meta"]["display_bars"] == len(payload["data"][0]["x"])


def test_figure_range_follows_display_window():
    from analysis.chart_figure import build_figure
    from analysis.chart_history import display_window, load_chart_frame

    history = load_chart_frame("SBER", "D")
    shown = display_window(history, "3m")
    figure = build_figure("SBER", shown, history, [], [], source="MOEX ISS sqlite")
    axis = figure.layout.xaxis.range
    left = pd.Timestamp(shown.index[0])
    last = pd.Timestamp(shown.index[-1])
    assert pd.Timestamp(axis[0]) == left
    assert last <= pd.Timestamp(axis[1]) <= last + (last - left) * 0.15


def test_candles_do_not_wait_for_wave_search(monkeypatch):
    from web.routers import charts

    def boom(*_args, **_kwargs):
        raise AssertionError("свечи не должны запускать поиск волн")

    monkeypatch.setattr(charts, "analyze_history", boom)
    response = client.get("/chart/GAZP/candles", params={"tf": "D", "period": "1y"})
    assert response.status_code == 200
    names = [trace.get("name") for trace in response.json()["data"]]
    assert "Свечи" in names
    assert "Объём" in names


def test_segment_rejects_reversed_dates():
    response = client.get("/chart/GAZP/segment", params={"start": "2026-12-18", "end": "2026-01-01"})
    assert response.status_code == 400


def test_segment_rejects_short_window():
    response = client.get("/chart/GAZP/segment", params={"start": "2026-12-01", "end": "2026-12-05"})
    assert response.status_code == 400
    assert "30" in response.json()["detail"]


def test_segment_includes_all_intraday_bars_on_the_end_date(monkeypatch):
    from web.routers import charts

    first = pd.date_range("2026-12-17 00:00", periods=20, freq="h")
    second = pd.date_range("2026-12-18 00:00", periods=20, freq="h")
    index = first.append(second)
    frame = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1.}, index=index)
    captured = {}
    monkeypatch.setattr(charts, "_load", lambda *_args: (frame, "1H"))

    def analyze(_symbol, window, _timeframe):
        captured["window"] = window
        return [], None, []

    monkeypatch.setattr(charts, "analyze_found", analyze)
    response = client.get("/chart/SBER/segment", params={"tf": "1H", "start": "2026-12-17", "end": "2026-12-18"})
    assert response.status_code == 200
    assert response.json()["analysis_bars"] == 40
    assert captured["window"].index[-1] == pd.Timestamp("2026-12-18 19:00")
