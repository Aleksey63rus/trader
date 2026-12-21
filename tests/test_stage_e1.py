"""Этап E.1: контроль вероятностей, русификация и запрет подмены score."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from analysis.evidence import Episode, Group, frequency_for_screen, historical_counts, validation_summary
from analysis.history import load_history, load_sqlite_daily
from analysis.labels_ru import role_ru, status_ru
from analysis.models import WaveCount, guideline_score
from analysis.probability import atr_band, boundary_of
from analysis.scenario_panel import build_scenario_panel
from web.routers.charts import analyze_history

ROOT = Path(__file__).resolve().parents[1]
G = Group("DEMO", "working_mtf", "TE-2026-12", "stage_e1", "D", "primary", "impulse", "3", "up", "atr_le_2", "atr_le_2", "strict")
T = date(2026, 4, 1)
R = Episode("a", G, date(2026, 2, 1), date(2026, 3, 2), date(2026, 2, 20), "target_first")


def test_stage_e_snapshot_is_not_replaced_by_full_history() -> None:
    original, name, _source = load_history("SBER")
    live, live_name, _live_source = load_history("SBER", live=True)
    assert name == "SBER_ISS_D.csv"
    assert str(original.index[0].date()) == "2022-01-03"
    assert live_name == "SBER.sqlite"
    assert str(live.index[0].date()) == "2007-07-20"
    assert len(live) > len(original)


def test_market_bounds_keep_actual_starts() -> None:
    imoexf = load_sqlite_daily("IMOEXF")
    ticker_t = load_sqlite_daily("T")
    imoex2 = load_sqlite_daily("IMOEX2")
    assert str(imoexf.index[0].date()) == "2023-11-14"
    assert str(ticker_t.index[0].date()) == "2019-10-28"
    assert str(imoex2.index[0].date()) == "2020-06-22"
    assert float(imoex2["volume"].iloc[0]) == 0.0


def test_score_is_not_used_as_probability() -> None:
    panel = dict(symbol="DEMO", snapshot="fixture", asOf=T.isoformat(), demo=False, horizon=20)
    scenario = dict(key="event", target=105, cancel=95, direction="up", boundary="strict", status="active", score=1.0, coverage=1.0)
    assert frequency_for_screen([], G, panel, scenario) is None
    wide = historical_counts([R], G, T)
    assert wide["n"] == 1
    assert wide["interval_width"] > 0.20
    assert frequency_for_screen([R], G, panel, scenario) is None


def test_future_outcomes_are_excluded() -> None:
    late = Episode("b", G, date(2026, 3, 20), date(2026, 4, 20), date(2026, 4, 10), "target_first")
    assert historical_counts([late], G, T)["n"] == 0


def test_validation_does_not_accept_pending() -> None:
    try:
        validation_summary([("a", 0.4, 0.2, "pending")])
    except ValueError:
        return
    raise AssertionError("pending нельзя включать в проверку вероятности")


def test_russian_labels_hide_internal_codes() -> None:
    assert role_ru("primary") == "Основной сценарий"
    assert role_ru("alternate") == "Другой возможный сценарий"
    assert status_ru("developing") == "Формирующаяся разметка"
    assert status_ru("complete") == "Завершённая форма разметки"
    assert status_ru("unlabeled") == "Подходящая модель пока не найдена"


def test_group_bands_are_fixed() -> None:
    assert atr_band(1.0, 1.0) == "atr_le_1"
    assert atr_band(1.5, 1.0) == "atr_le_2"
    assert atr_band(3.0, 1.0) == "atr_le_4"
    assert atr_band(5.0, 1.0) == "atr_gt_4"
    assert boundary_of("impulse", "4") == "touch"
    assert boundary_of("impulse", "3") == "strict"


def test_htf_weight_can_change_score() -> None:
    without = guideline_score([(0.30, 1.0), (0.20, 0.0), (0.15, 0.0), (0.15, 0.0), (0.10, 0.0), (0.10, "NOT_APPLICABLE")])
    with_pass = guideline_score([(0.30, 1.0), (0.20, 0.0), (0.15, 0.0), (0.15, 0.0), (0.10, 0.0), (0.10, 1.0)])
    with_fail = guideline_score([(0.30, 1.0), (0.20, 0.0), (0.15, 0.0), (0.15, 0.0), (0.10, 0.0), (0.10, 0.0)])
    assert without[0] != with_pass[0]
    assert with_pass[0] > with_fail[0]


def test_live_panel_does_not_publish_score_as_probability() -> None:
    history, _name, _source = load_history("X5", live=True)
    counts, weekly = analyze_history("X5", history)
    panel = build_scenario_panel(
        symbol="X5",
        frame=history,
        counts=counts,
        snapshot="test",
        weekly_bars=0 if weekly is None else len(weekly),
    )
    assert panel["demo"] is False
    assert panel["horizon"] is None
    assert panel["policy"] == "level-until-event-v1"
    for scenario in panel["scenarios"]:
        estimate = scenario.get("estimate")
        if estimate is None:
            continue
        assert estimate.get("state") != "validated" or estimate.get("passed") is True
        assert "score" not in estimate
        if scenario.get("score") is not None and estimate.get("p") is not None:
            assert estimate["p"] != scenario["score"]


def test_original_stage_e_files_remain() -> None:
    report = (ROOT / "docs" / "STAGE_E_REPORT.md").read_text(encoding="utf-8")
    assert "25/171 = 14.6%" in report
    assert "27/134 = 20.1%" in report
    assert (ROOT / "research" / "stage_e" / "SBER_summary.json").exists()
