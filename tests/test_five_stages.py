"""Проверки пяти этапов улучшения: скорость, данные на экране, архив и кэш."""
from __future__ import annotations

import time

import pandas as pd
from fastapi.testclient import TestClient

from analysis.count_engine import _htf_key, _htf_primary, clear_htf_cache
from analysis.history import daily_list_stats, last_bar_is_open, load_sqlite_daily
from web.app import app
from web.routers import charts, scan

client = TestClient(app)


def test_instrument_list_uses_daily_tail_and_cache():
    stats = daily_list_stats("SBER")
    frame = load_sqlite_daily("SBER")
    assert stats["bars"] == len(frame)
    assert stats["end"] == str(frame.index[-1].date())
    assert stats["last"] == float(frame["close"].iloc[-1])
    first = client.get("/api/instruments")
    started = time.perf_counter()
    second = client.get("/api/instruments")
    elapsed = time.perf_counter() - started
    assert first.status_code == 200
    assert second.status_code == 200
    assert elapsed < 1.0
    loaded = [row for row in second.json()["instruments"] if row.get("loaded")]
    assert len(loaded) == 3
    assert {row["symbol"] for row in loaded} == {"SBER", "GAZP", "IMOEX2"}


def test_repeat_scan_does_not_start_a_new_search(monkeypatch):
    scan._SCAN_CACHE.clear()
    calls = {"n": 0}
    original = scan.analyze_history

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(scan, "analyze_history", counted)
    first = client.get("/api/scan/SBER")
    second = client.get("/api/scan/SBER")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["end"]
    assert first.json()["status"]
    assert "tf=D" in first.json()["chart"]
    assert calls["n"] == 1


def test_repeat_review_extra_reuses_cached_notes(monkeypatch):
    charts._EXTRA_CACHE.clear()
    first = client.get("/chart/SBER/review-extra", params={"tf": "D"})
    assert first.status_code == 200

    def boom(*_args, **_kwargs):
        raise AssertionError("повторный review-extra не должен заново разбирать ту же историю")

    monkeypatch.setattr(charts, "analyze_found", boom)
    monkeypatch.setattr(charts, "_review_extra", boom)
    second = client.get("/chart/SBER/review-extra", params={"tf": "D"})
    assert second.status_code == 200
    assert second.json()["stability"] == first.json()["stability"]


def test_chart_marks_source_unit_and_bad_ohlc():
    response = client.get("/chart/IMOEX2/candles", params={"tf": "D", "period": "1y"})
    assert response.status_code == 200
    payload = response.json()
    title = payload["layout"]["title"]
    text = title["text"] if isinstance(title, dict) else title
    assert "пунктах" in text
    assert "без поправок на выплаты" in text
    notes = " ".join(payload["layout"]["meta"]["screen_notes"])
    assert "Мосбиржи" in notes
    assert "пунктах" in notes
    assert payload["layout"]["meta"]["bad_ohlc_dates"]
    assert "07.07.2025" in notes
    assert payload["layout"]["meta"]["zero_volume"] is True


def test_open_bar_helper_marks_current_day():
    index = pd.to_datetime(["2026-12-17", "2026-12-18"])
    frame = pd.DataFrame(
        {"open": [1, 2], "high": [2, 3], "low": [1, 2], "close": [2, 3], "volume": [1, 1]},
        index=index,
    )
    assert last_bar_is_open(frame, "D", now="2026-12-18 12:00:00")
    assert not last_bar_is_open(frame, "D", now="2026-12-19 12:00:00")


def test_live_history_archive_covers_working_list_and_keeps_stage_e_separate():
    page = client.get("/history")
    assert page.status_code == 200
    assert "полной истории" in page.text
    denied = client.get("/api/live-scenarios/IMOEX")
    assert denied.status_code == 404
    archive = client.get("/api/scenarios/GAZP")
    assert archive.status_code == 404
    live = client.get("/api/live-scenarios/SBER", params={"as_of": "2026-12-18"})
    assert live.status_code == 200
    panel = live.json()["scenario_panel"]
    assert panel["symbol"] == "SBER"
    assert panel["asOf"] == "2026-12-18"
    assert live.json()["source"] == "full_history"
    assert len(live.json()["candles"][0]) == 6


def test_refresh_rejects_unknown_ticker():
    response = client.post("/api/markets/refresh", json={"ticker": "IMOEX"})
    assert response.status_code == 400


def test_weekly_cache_key_changes_when_low_changes():
    index = pd.date_range("2022-01-07", periods=72, freq="7D")
    close = [100.0 + value for value in range(72)]
    original = pd.DataFrame(
        {"open": close, "high": [value + 2 for value in close], "low": [value - 2 for value in close], "close": close, "volume": 100.0},
        index=index,
    )
    corrected = original.copy()
    corrected.iloc[10, corrected.columns.get_loc("low")] -= 25
    assert _htf_key(original, "CHECK") != _htf_key(corrected, "CHECK")
    clear_htf_cache()
    _htf_primary(original, "CHECK", use_cache=True)
    cached = _htf_primary(corrected, "CHECK", use_cache=True)
    actual = _htf_primary(corrected, "CHECK", use_cache=False)
    left = None if cached is None else [(p["idx"], p["price"]) for p in cached.points]
    right = None if actual is None else [(p["idx"], p["price"]) for p in actual.points]
    assert left == right


def test_finance_page_lists_working_instruments_in_russian(tmp_path, monkeypatch):
    import importlib
    app_module = importlib.import_module("web.app")
    monkeypatch.setattr(app_module, "ROOT_DIR", tmp_path)
    old = tmp_path / "research" / "finance"
    old.mkdir(parents=True)
    (old / "summary.json").write_text('[{"symbol":"SBER","status":"ok","pnl":9999999}]', encoding="utf8")
    page = client.get("/finance")
    assert page.status_code == 200
    assert "нужен новый расчёт" in page.text
    assert "9 999 999" not in page.text
    assert "Сбербанк" in page.text
    assert ">ok<" not in page.text
    for symbol in ("SBER", "GAZP", "IMOEX2"):
        assert symbol in page.text
    assert "IMOEXF" not in page.text
    assert "X5" not in page.text


def test_home_and_scan_keep_readable_navigation():
    home = client.get("/").text
    assert "instrument-dates" in home
    assert "Открыть график" in home
    assert "Разделы" in home
    assert "/check" in home
    check = client.get("/check").text
    assert "fitHomeChart" in check
    assert "displayModeBar:false" in check
    scan = client.get("/scan").text
    assert "loadOverview()" in scan
    assert "chart-links" in scan
    assert "/api/instruments" in scan


def test_chart_page_has_count_switch_and_russian_dates():
    page = client.get("/chart/SBER/view").text
    assert "Основной счёт" in page
    assert "Комбинация" in page
    assert "дд.мм.гггг" in page
    assert "Обновить историю" in page
