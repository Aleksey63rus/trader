"""Этап E: причинный аналитический бэктест без финансового результата."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from analysis.count_engine import analyze, clear_htf_cache
from analysis.forecast_eval import evaluate_forecast
from analysis.history import display_tail, load_history
from analysis.models import WaveCount
from analysis.mtf import nested_in_parent
from analysis.research_e import advance_active, freeze_hypothesis, summarize
from web.app import app
from web.routers.charts import analyze_history


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(
        {
            "open": [row[0] for row in rows],
            "high": [row[1] for row in rows],
            "low": [row[2] for row in rows],
            "close": [row[3] for row in rows],
            "volume": [1.0] * len(rows),
        },
        index=idx,
    )


def test_target_before_invalidation() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 106, 99.5, 105), (105, 105, 90, 91)])
    result = evaluate_forecast(
        frame, 0, direction="UP", target={"kind": "level", "price": 105},
        invalidation=95, current_wave="3", pattern="impulse", horizon=5,
    )
    assert result["outcome"] == "target_first"


def test_invalidation_before_target() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 101, 94, 95), (95, 110, 95, 109)])
    result = evaluate_forecast(
        frame, 0, direction="UP", target={"kind": "level", "price": 108},
        invalidation=95, current_wave="3", pattern="impulse", horizon=5,
    )
    assert result["outcome"] == "invalidated"


def test_same_bar_target_and_invalidation_is_ambiguous() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 110, 90, 100)])
    result = evaluate_forecast(
        frame, 0, direction="UP", target={"kind": "level", "price": 108},
        invalidation=95, current_wave="3", pattern="impulse", horizon=5,
    )
    assert result["outcome"] == "ambiguous"


def test_horizon_expiry_and_pending() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100)])
    expired = evaluate_forecast(
        frame, 0, direction="UP", target={"kind": "level", "price": 120},
        invalidation=90, current_wave="3", pattern="impulse", horizon=2,
    )
    pending = evaluate_forecast(
        frame, 1, direction="UP", target={"kind": "level", "price": 120},
        invalidation=90, current_wave="3", pattern="impulse", horizon=5,
    )
    assert expired["outcome"] == "expired"
    assert pending["outcome"] == "pending"


def test_target_reached_before_forecast_is_not_success() -> None:
    frame = _frame([(100, 110, 99, 100), (100, 101, 99, 100), (100, 102, 99, 101)])
    result = evaluate_forecast(
        frame, 1, direction="UP", target={"kind": "level", "price": 108},
        invalidation=90, current_wave="3", pattern="impulse", horizon=5, start_idx=0,
    )
    assert result["outcome"] == "already_reached"


def test_old_price_touch_outside_structure_is_not_already_reached() -> None:
    frame = _frame([(100, 110, 99, 100), (100, 101, 99, 100), (100, 109, 99, 108)])
    result = evaluate_forecast(
        frame, 1, direction="UP", target={"kind": "level", "price": 108},
        invalidation=90, current_wave="3", pattern="impulse", horizon=5, start_idx=1,
    )
    assert result["outcome"] == "target_first"


def test_cluster_touch_and_gap_count_as_target() -> None:
    frame = _frame([(100, 101, 99, 100), (112, 113, 111, 112)])
    cluster = evaluate_forecast(
        frame, 0, direction="UP", target={"kind": "cluster", "low": 110, "high": 114},
        invalidation=90, current_wave="3", pattern="impulse", horizon=3,
    )
    assert cluster["outcome"] == "target_first"


def test_no_target_is_not_a_failure() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 101, 99, 100)])
    result = evaluate_forecast(
        frame, 0, direction="UP", target=None, invalidation=90,
        current_wave="3", pattern="impulse", horizon=3,
    )
    assert result["outcome"] == "no_target"


def test_repeated_hypothesis_is_one_episode_and_change_starts_another() -> None:
    episodes: list[dict] = []
    active: dict = {}
    first = {"identity": ("same",), "kind": "developing_forecast", "formed_at": "d1", "observations": 1}
    again = {"identity": ("same",), "kind": "developing_forecast", "formed_at": "d2", "observations": 1}
    changed = {"identity": ("other",), "kind": "developing_forecast", "formed_at": "d3", "observations": 1}
    active = advance_active(episodes, active, [first])
    active = advance_active(episodes, active, [again])
    active = advance_active(episodes, active, [changed])
    assert len(episodes) == 2
    assert episodes[0]["observations"] == 2
    assert episodes[1]["identity"] == ("other",)


def test_score_change_does_not_create_episode() -> None:
    count = WaveCount(
        symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
        status="developing", direction="UP", current_wave="3", current_wave_status="developing",
        points=[{"idx": 0, "timestamp": "2024-01-01", "price": 100, "kind": "LOW"}],
        targets=[{"kind": "level", "id": "w3", "price": 120}],
        invalidation_price=90, score=0.4, score_coverage=0.3,
    )
    first = freeze_hypothesis(count, formed_at="2024-01-10", formed_idx=10, close=110)
    count.score = 0.9
    count.role = "alternate"
    second = freeze_hypothesis(count, formed_at="2024-01-11", formed_idx=11, close=111)
    assert first["identity"] == second["identity"]


def test_unlabeled_and_denominator() -> None:
    episodes = [
        {"kind": "unlabeled", "observations": 3, "outcome": "unlabeled", "role": "primary"},
        {"kind": "developing_forecast", "observations": 1, "outcome": "target_first", "role": "primary", "pattern": "impulse", "direction": "UP", "current_wave": "3", "bars_to_event": 2, "score": 1.0, "score_coverage": 0.4},
        {"kind": "developing_forecast", "observations": 1, "outcome": "invalidated", "role": "alternate", "pattern": "impulse", "direction": "UP", "current_wave": "3", "bars_to_event": 1, "score": 0.5, "score_coverage": 0.4},
        {"kind": "no_target", "observations": 1, "outcome": "no_target", "role": "primary", "pattern": "triangle", "direction": "UP", "current_wave": "E"},
    ]
    summary = summarize(episodes, observations=10, unlabeled_observations=3)
    assert summary["unlabeled_rate"]["denominator"] == 10
    assert summary["target_first"]["count"] == 1
    assert summary["target_first"]["denominator"] == 2
    assert summary["no_target_episodes"] == 1


def test_completed_parent_uses_right_time_bound() -> None:
    parent = WaveCount(
        symbol="TEST", timeframe="W", degree="primary", pattern="impulse", status="complete",
        direction="UP", current_wave="3", current_wave_status="complete",
        points=[
            {"timestamp": "2024-01-05", "price": 1, "kind": "LOW", "idx": 0},
            {"timestamp": "2024-02-02", "price": 2, "kind": "HIGH", "idx": 1},
            {"timestamp": "2024-03-01", "price": 1.5, "kind": "LOW", "idx": 2},
            {"timestamp": "2024-04-05", "price": 3, "kind": "HIGH", "idx": 3},
        ],
    )
    child = WaveCount(
        symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse", status="developing",
        direction="UP", current_wave="3",
        points=[
            {"timestamp": "2024-03-08", "price": 1.6, "kind": "LOW", "idx": 0},
            {"timestamp": "2024-04-12", "price": 2.2, "kind": "HIGH", "idx": 1},
        ],
    )
    assert nested_in_parent(child, parent) is False


def test_cached_and_plain_analysis_match() -> None:
    history, _name, _source = load_history("SBER")
    prefix = history.iloc[:160]
    clear_htf_cache()
    weekly = __import__("analysis.mtf", fromlist=["weekly_from_daily"]).weekly_from_daily(prefix)
    cached = [item.to_dict() for item in analyze(prefix, symbol="SBER", htf_df=weekly, use_cache=True)]
    clear_htf_cache()
    plain = [item.to_dict() for item in analyze(prefix, symbol="SBER", htf_df=weekly, use_cache=False)]
    assert cached == plain


def test_display_window_does_not_cut_analysis_history() -> None:
    history, _name, _source = load_history("SBER")
    shown = display_tail(history, 220)
    assert len(history) > len(shown)
    assert shown.index[-1] == history.index[-1]


def test_chart_and_api_share_analysis_slice() -> None:
    from analysis.chart_history import display_window, load_chart_frame

    history = load_chart_frame("SBER", "D")
    counts, weekly = analyze_history("SBER", history)
    client = TestClient(app)
    payload = client.get("/chart/SBER/analysis?bars=220").json()
    assert payload["analysis_bars"] == len(history)
    assert payload["display_bars"] == len(display_window(history, "1y"))
    assert payload["weekly_bars"] == len(weekly)
    assert payload["last_closed_candle"]
    assert payload["last_saved_candle"]
    assert [item["pattern"] for item in payload["hypotheses"]] == [item.pattern for item in counts]
    assert [item["current_wave"] for item in payload["hypotheses"]] == [item.current_wave for item in counts]
    assert payload["hypotheses"][0]["points"] == counts[0].points


def test_prefix_decision_ignores_future_bars() -> None:
    history, _name, _source = load_history("SBER")
    prefix = history.iloc[:180]
    saved = [item.to_dict() for item in analyze(prefix, symbol="SBER")]
    analyze(history.iloc[:220], symbol="SBER")
    replay = [item.to_dict() for item in analyze(prefix, symbol="SBER")]
    assert saved == replay


def test_frozen_forecast_is_not_rewritten() -> None:
    count = WaveCount(
        symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
        status="developing", direction="UP", current_wave="3",
        points=[{"idx": 1, "timestamp": "2024-01-02", "price": 10, "kind": "LOW"}],
        targets=[{"kind": "level", "id": "t", "price": 12}],
        invalidation_price=9, score=0.5,
    )
    frozen = freeze_hypothesis(count, formed_at="2024-01-03", formed_idx=2, close=11)
    count.points[0]["price"] = 99
    count.invalidation_price = 1
    assert frozen["points"][0]["price"] == 10
    assert frozen["invalidation_price"] == 9
