"""Причинность сценариев и проверка привязки к загруженным данным."""
from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from analysis.models import WaveCount
from analysis.data_fingerprint import data_slice_id
from analysis.research_e import freeze_hypothesis
from analysis.scenario_panel import build_scenario_panel
from analysis.scenario_timeline import LIVE_POLICY, Issue, archive, day_panel, history_at, timeline
from config import RULES_VERSION


def _fixture(tmp_path, monkeypatch, *, bars=26, hit=False):
    import analysis.event_research as event_research

    dates = pd.date_range("2024-01-01", periods=bars, freq="D")
    frame = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1.}, index=dates)
    if hit:
        frame.iloc[18, frame.columns.get_loc("high")] = 106.
    snapshot = f"TEST:D:{data_slice_id(frame)[:16]}:{RULES_VERSION}"
    count = WaveCount(symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
                      status="developing", direction="UP", role="primary", current_wave="3",
                      current_wave_status="developing", invalidation_price=90.,
                      points=[{"idx": 0, "confirmed_idx": 0, "timestamp": str(dates[0]),
                               "price": 100., "kind": "LOW"}],
                      targets=[{"kind": "level", "id": "near", "price": 105.},
                               {"kind": "level", "id": "far", "price": 120.}])
    row = freeze_hypothesis(count, formed_at=str(dates[15]), formed_idx=15, close=100.)
    row.update(data_snapshot_id=snapshot, experiment="E5", horizon_bars=None,
               observations=bars-15, last_seen=str(dates[-1]))
    monkeypatch.setattr(event_research, "EVENT_ROOT", tmp_path)
    monkeypatch.setattr(event_research, "code_fingerprint", lambda: "fixture")
    monkeypatch.setattr(event_research, "WARMUP_BARS", 15)
    event_research.publish_research("TEST", frame, [row], code_sha256="fixture")
    return frame, count, row, snapshot


def _panel(frame, count, snapshot):
    return build_scenario_panel(symbol="TEST", frame=frame, counts=[count], snapshot=snapshot, weekly_bars=10)


def test_completed_markup_does_not_expose_an_active_cancel_level(tmp_path, monkeypatch):
    import analysis.scenario_panel as scenario_panel

    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(scenario_panel, "_issued_scenarios", lambda *_args: {})
    count.status = "complete"
    count.current_wave_status = "complete"
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "completed_structure"
    assert scenario["target"] is None and scenario["cancel"] is None
    assert count.invalidation_price == 90.  # исходная структурная граница сохранена


def test_first_issue_and_remaining_horizon_are_preserved(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "active"
    assert scenario["issued"] == "2024-01-16"
    assert scenario["elapsed"] == 10
    assert scenario["target"] == 105.
    assert scenario["estimate"] is None


def test_reached_target_is_not_restarted(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch, hit=True)
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "target_first"
    assert scenario["target"] == 105.
    assert scenario["ended"] == "2024-01-19"
    assert scenario["elapsed"] == 3


def test_file_hash_change_keeps_issue_when_daily_digest_matches(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch, hit=True)
    scenario = _panel(frame, count, "changed-file-hash")["scenarios"][0]
    assert scenario["status"] == "target_first"
    assert scenario["issued"] == "2024-01-16"
    assert scenario["target"] == 105.
    assert scenario["estimate"] is None
    assert snapshot != "changed-file-hash"


def test_changed_daily_prices_do_not_confirm_issue(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch, hit=True)
    changed = frame.copy()
    changed.iloc[0, changed.columns.get_loc("close")] += 1
    scenario = _panel(changed, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "diagnostic"
    assert scenario["issued"] is None and scenario["estimate"] is None


def test_verified_snapshot_can_confirm_earlier_prefix_without_future_prices(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch, bars=45)
    scenario = _panel(frame.iloc[:25], count, snapshot)["scenarios"][0]
    assert scenario["status"] == "active"
    assert scenario["issued"] == "2024-01-16"
    assert scenario["elapsed"] == 9


def test_single_new_bar_can_continue_same_confirmed_structure(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    next_day = frame.iloc[[-1]].copy()
    next_day.index = [frame.index[-1] + pd.Timedelta(days=1)]
    extended = pd.concat([frame, next_day])
    scenario = _panel(extended, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "active"
    assert scenario["issued"] == "2024-01-16"
    assert scenario["elapsed"] == 11
    next_day.index = [next_day.index[0] + pd.Timedelta(days=1)]
    extended_twice = pd.concat([extended, next_day])
    scenario = _panel(extended_twice, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "diagnostic"
    assert scenario["issued"] is None


def test_changed_research_journal_is_not_trusted(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    journal = next((tmp_path / "TEST").glob("*/episodes.json"))
    journal.write_text('{"E5": []}', encoding="utf8")
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "diagnostic"
    assert scenario["issued"] is None


def test_database_hash_without_daily_digest_does_not_confirm_issue(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    path = next((tmp_path / "TEST").glob("*/summary.json"))
    meta = json.loads(path.read_text(encoding="utf8"))
    del meta["daily_data_sha256"]
    path.write_text(json.dumps(meta), encoding="utf8")
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "diagnostic"
    assert scenario["issued"] is None and scenario["estimate"] is None


def test_correction_with_structural_invalidation_has_no_simple_forecast(tmp_path, monkeypatch):
    frame, count, _, snapshot = _fixture(tmp_path, monkeypatch)
    count.pattern = "triangle"
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "complex_rules"
    assert scenario["target"] == 105.
    assert scenario["cancel"] is None and scenario["estimate"] is None


def test_no_future_outcome_or_automatic_restart(tmp_path, monkeypatch):
    frame, _, row, _ = _fixture(tmp_path, monkeypatch, hit=True)
    prefix_issues, _ = timeline(frame.iloc[:18], [row])
    complete_issues, _ = timeline(frame, [row])
    assert prefix_issues[0].outcome == "pending"
    assert complete_issues[0].outcome == "target_first"
    assert prefix_issues[0].target == complete_issues[0].target == 105.
    assert prefix_issues[0].index == complete_issues[0].index == 15


def test_scenario_continues_beyond_old_research_window(tmp_path, monkeypatch):
    frame, count, row, snapshot = _fixture(tmp_path, monkeypatch, bars=45)
    # Через 29 свечей без события сценарий остаётся открытым.
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "active"
    assert scenario["elapsed"] == 29
    assert scenario["horizon"] is None
    # Более позднее достижение не меняет факт, известный на прежнюю дату.
    frame.iloc[38, frame.columns.get_loc("high")] = 106.
    from analysis.event_research import publish_research
    snapshot = f"TEST:D:{data_slice_id(frame)[:16]}:{RULES_VERSION}"
    row["data_snapshot_id"] = snapshot
    publish_research("TEST", frame, [row], code_sha256="fixture")
    before, _ = timeline(frame.iloc[:38], [row], policy=LIVE_POLICY)
    after, _ = timeline(frame, [row], policy=LIVE_POLICY)
    assert before[0].outcome == "pending"
    assert after[0].outcome == "target_first"
    assert after[0].event_index == 38
    scenario = _panel(frame, count, snapshot)["scenarios"][0]
    assert scenario["status"] == "target_first"
    assert scenario["elapsed"] == 23
    assert scenario["estimate"] is None


def test_sber_archive_displays_late_target_as_reached():
    frame, rows, days, snapshot = archive("SBER")
    day = next(item for item in days if item["date"] == "2026-04-23")
    panel = day_panel(frame, rows, day, snapshot)
    primary = panel["scenarios"][0]
    assert primary["issued"] == "2026-02-19"
    assert primary["status"] == "target_first"
    assert primary["ended"] == "2026-04-23"
    assert primary["elapsed"] > 20
    assert panel["policy"] == LIVE_POLICY
    assert panel["horizon"] is None
    assert primary["historical"] is None


def test_opening_gap_resolves_order_but_intraday_double_hit_is_ambiguous(tmp_path, monkeypatch):
    frame, _, row, _ = _fixture(tmp_path, monkeypatch)
    day = frame.index[16]
    frame.loc[day, ["open", "high", "low"]] = [106., 107., 89.]
    assert timeline(frame, [row], policy=LIVE_POLICY)[0][0].outcome == "target_first"
    frame.loc[day, ["open", "high", "low"]] = [89., 107., 88.]
    assert timeline(frame, [row], policy=LIVE_POLICY)[0][0].outcome == "invalidated"
    frame.loc[day, ["open", "high", "low"]] = [100., 107., 89.]
    assert timeline(frame, [row], policy=LIVE_POLICY)[0][0].outcome == "ambiguous"


def test_historical_windows_do_not_overlap_and_wait_for_full_horizon():
    group = ("TEST", "snap", "rules", "policy", "E5", "D", "primary")
    def issue(index, outcome):
        return Issue(str(index), index, 105., outcome, None, group, "primary", "strict")
    items = [issue(0, "target_first"), issue(10, "expired"), issue(20, "invalidated"),
             issue(25, "target_first")]
    result = history_at(items, issue(40, "pending"))
    assert (result["n"], result["hits"], result["invalidated"], result["expired"]) == (2, 1, 1, 0)
    assert result["through"] == 40


def test_historical_panel_does_not_read_future_prices():
    frame, rows, days, snapshot = archive("SBER")
    day = days[len(days)//2]
    expected = day_panel(frame, rows, day, snapshot)
    altered = frame.copy()
    altered.iloc[int(day["idx"])+1:, altered.columns.get_loc("high")] *= 2
    assert day_panel(altered, rows, day, snapshot) == expected


def test_chart_slice_id_covers_hidden_history_and_all_ohlcv_fields():
    frame = pd.DataFrame({"open": [10., 11.], "high": [12., 13.], "low": [9., 10.],
                          "close": [11., 12.], "volume": [5., 6.]},
                         index=pd.date_range("2024-01-01", periods=2))
    original = data_slice_id(frame)
    for column in frame.columns:
        changed = frame.copy()
        changed.iloc[0, changed.columns.get_loc(column)] += 1
        assert data_slice_id(changed) != original


def test_graph_and_scenario_api_expose_same_full_daily_slice(tmp_path, monkeypatch):
    from web.app import app
    import web.routers.charts as charts

    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    frame = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1.}, index=dates)
    source = tmp_path / "TEST.sqlite"
    source.write_text("fixture", encoding="utf8")
    monkeypatch.setattr(charts, "load_chart_frame", lambda *_args, **_kw: frame)
    monkeypatch.setattr(charts, "snapshot_path", lambda *_args, **_kw: (source, "local CSV"))
    monkeypatch.setattr(charts, "analyze_history", lambda *_args: ([], None))
    monkeypatch.setattr(charts, "analyze_found", lambda *_args: ([], None, []))
    monkeypatch.setattr(charts, "find_swings", lambda *_args, **_kw: [])
    monkeypatch.setattr(charts, "find_swings_stable", lambda *_args, **_kw: [])
    monkeypatch.setattr(charts, "LAST_BEST_CORRECTION", {})
    client = TestClient(app)
    figure = client.get("/chart/SBER/data").json()
    analysis = client.get("/chart/SBER/analysis").json()
    assert figure["layout"]["meta"]["data_slice_id"] == analysis["data_slice_id"]
    assert analysis["data_slice_id"] == data_slice_id(frame)
    assert figure["layout"]["meta"]["symbol"] == analysis["symbol"] == "SBER"


def test_unadjusted_diagnostics_do_not_authorize_probability(monkeypatch):
    from types import SimpleNamespace
    import research.validate_stage_e1 as validator

    item = SimpleNamespace(key="one", group="g", outcome="target_first")
    monkeypatch.setattr(validator, "load_market_episodes", lambda _symbol: ([item], {"snapshot": "s"}))
    monkeypatch.setattr(validator, "split_validation", lambda _items: {"development": [item], "test": [item]})
    monkeypatch.setattr(validator, "baseline_frequency", lambda _items: 0.5)
    monkeypatch.setattr(validator, "frequency_ready", lambda _hits, _n: True)
    result = validator.validate_symbol("TEST")
    assert result["passes_unadjusted_screen"] is True
    assert result["published_validated"] is False


def test_chart_recomputes_weekly_context_after_high_or_low_correction():
    import numpy as np
    import web.routers.charts as charts
    from analysis.count_engine import _htf_primary

    index = pd.date_range("2022-01-07", periods=72, freq="7D")
    number = np.arange(len(index))
    close = 100 + np.sin(number / 3) * 8 + number * 0.1
    original = pd.DataFrame({"open": close, "high": close + 2, "low": close - 2,
                             "close": close, "volume": 100.}, index=index)
    corrected = original.copy()
    corrected.loc[index[10], "low"] -= 25
    _, before = charts.analyze_history("TEST", original)
    _, after = charts.analyze_history("TEST", corrected)
    assert before.index.equals(after.index) and before.close.equals(after.close)
    assert after.low.iloc[10] == before.low.iloc[10] - 25
    first = _htf_primary(before, "TEST", use_cache=True)
    second = _htf_primary(after, "TEST", use_cache=True)
    assert first is not None and second is not None
    assert first.points != second.points
    assert second == _htf_primary(after, "TEST", use_cache=False)
