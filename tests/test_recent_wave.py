from copy import deepcopy

import pandas as pd

from analysis.models import WaveCount
from analysis.recent_wave import analyze_recent_wave
from analysis.swing_detector import SwingPoint
from config import LOOKBACK


def example_history():
    # Последние два дня — фактические суббота и воскресенье, без заполнения пятничного разрыва.
    stamps = pd.to_datetime([
        "2026-12-14 10:00", "2026-12-14 18:00", "2026-12-15 10:00", "2026-12-15 18:00",
        "2026-12-16 10:00", "2026-12-16 18:00", "2026-12-17 10:00", "2026-12-17 18:00",
        "2026-12-18 10:00", "2026-12-18 18:00", "2026-12-19 10:00", "2026-12-19 18:00",
        "2026-12-20 10:00", "2026-12-20 17:00", "2026-12-20 21:00",
    ])
    return pd.DataFrame({"open": 100., "high": 110., "low": 90., "close": 100., "volume": 10.,
                         "confirmed_at": stamps + pd.Timedelta(hours=1)}, index=stamps)


def example_count(history, score=0.9, *, confirmed=12, role="primary"):
    points = [{"idx": i, "confirmed_idx": c, "timestamp": str(history.index[i]), "kind": k, "price": p}
              for i, c, k, p in [(1, 3, "HIGH", 110.), (5, 7, "LOW", 90.), (9, confirmed, "HIGH", 110.)]]
    return WaveCount("SBER", "8H", "minor", "impulse", "developing", "DOWN", role=role,
                     points=points, score=score, rule_results=[{"rule": "hard", "result": "PASS"}])


def patch_search(monkeypatch, history):
    import analysis.recent_wave as module
    latest = SwingPoint(9, history.index[9], 110., "HIGH", confirmed_idx=12)
    monkeypatch.setattr(module, "find_swings", lambda frame, lookback, **kwargs: [latest] if lookback == LOOKBACK else [])
    monkeypatch.setattr(module, "calc_atr", lambda frame, period: pd.Series([1.] * len(frame)))
    monkeypatch.setattr(module, "apply_checklist", lambda count: count)


def test_recent_candidate_does_not_mutate_or_replace_original(monkeypatch):
    import analysis.recent_wave as module
    history = example_history()
    patch_search(monkeypatch, history)
    monkeypatch.setattr(module, "_refresh_structure", lambda *_args: None)
    original = example_count(history)
    before = deepcopy(original.to_dict())
    result = analyze_recent_wave(history, [original])
    assert result["state"] == "available"
    assert result["candidate"].role == "recent"
    assert original.to_dict() == before
    assert result["last_bar"] == "2026-12-20 21:00:00"
    assert result["latest_swing"]["earliest_confirmation_at"] == "2026-12-20 11:00:00"


def test_future_confirmation_and_only_unknown_rules_do_not_pass(monkeypatch):
    import analysis.recent_wave as module
    history = example_history()
    patch_search(monkeypatch, history)
    monkeypatch.setattr(module, "_refresh_structure", lambda *_args: None)
    future = example_count(history, confirmed=len(history))
    assert analyze_recent_wave(history, [future])["state"] == "no_candidate"
    wrong_confirmation = example_count(history, confirmed=11)
    assert analyze_recent_wave(history, [wrong_confirmation])["state"] == "no_candidate"
    unknown = example_count(history)
    unknown.rule_results = [{"rule": "unknown", "result": "UNKNOWN"}]
    assert analyze_recent_wave(history, [unknown])["state"] == "no_candidate"


def test_limit_is_reported_and_invalid_candidates_are_not_published(monkeypatch):
    import analysis.recent_wave as module
    history = example_history()
    patch_search(monkeypatch, history)
    rejected, remaining = example_count(history, 0.9), example_count(history, 0.8)
    def reject(count, *_args):
        count.rule_results = [{"rule": "broken", "result": "FAIL"}]
    monkeypatch.setattr(module, "_refresh_structure", reject)
    result = analyze_recent_wave(history, [rejected, remaining], inspect_cap=1)
    assert result["state"] == "limit"
    assert result["candidate"] is None
    assert result["inspected"] == 1 and result["eligible"] == 2


def test_a_valid_later_candidate_can_follow_a_rejected_one(monkeypatch):
    import analysis.recent_wave as module
    history = example_history()
    patch_search(monkeypatch, history)
    first, second = example_count(history, 0.9), example_count(history, 0.8)
    def refresh(count, *_args):
        if count.score == 0.9:
            count.status = "invalid"
    monkeypatch.setattr(module, "_refresh_structure", refresh)
    result = analyze_recent_wave(history, [first, second])
    assert result["state"] == "available"
    assert result["candidate"].score == 0.8
    assert result["inspected"] == 2


def test_opposite_extrema_in_same_candle_are_not_given_an_invented_order(monkeypatch):
    import analysis.recent_wave as module
    history = example_history()
    high = SwingPoint(9, history.index[9], 110., "HIGH", confirmed_idx=12)
    low = SwingPoint(9, history.index[9], 90., "LOW", confirmed_idx=12)
    monkeypatch.setattr(module, "find_swings", lambda *_args, **_kwargs: [high, low])
    result = analyze_recent_wave(history, [example_count(history)])
    assert result["state"] == "ambiguous_swing"
    assert result["candidate"] is None and result["latest_swing"] is None
    assert result["ambiguous_swing"]["high"] == 110.
    assert result["ambiguous_swing"]["low"] == 90.
    assert result["inspected"] == 0


def test_recent_overlay_is_hidden_and_separate_from_forecasts():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from analysis.chart_figure import add_recent_count
    history = example_history()
    count = example_count(history, role="recent")
    fig = make_subplots(rows=2, cols=1)
    fig.add_trace(go.Candlestick(x=history.index, open=history.open, high=history.high,
                                 low=history.low, close=history.close, name="Свечи"), row=1, col=1)
    assert add_recent_count(fig, count, history)
    overlay = fig.data[-1]
    assert overlay.name == "Предварительная разметка" and overlay.visible is False
    assert len(overlay.x) == len(count.points)
    assert len(fig.data) == 2
    count.role = "primary"
    assert not add_recent_count(fig, count, history)


def test_recent_example_stays_out_of_scenario_panel_and_matches_figure(monkeypatch):
    from fastapi.testclient import TestClient
    from web.app import app
    from web.routers import charts
    history = example_history()
    candidate = example_count(history, role="recent")
    candidate.current_wave = "3"
    recent = {"policy":"recent-confirmed-swing-v1", "state":"available", "candidate":candidate,
              "last_bar":str(history.index[-1]), "latest_swing":{"extremum_at":str(history.index[9]),
              "earliest_confirmation_at":str(history.index[12]), "kind":"HIGH", "price":110.},
              "eligible":2, "inspected":1, "inspect_cap":12}
    monkeypatch.setattr(charts, "_load", lambda *_args: (history, "8H"))
    monkeypatch.setattr(charts, "analyze_chart", lambda *_args: ([], None, [], None))
    monkeypatch.setattr(charts, "_recent_for_chart", lambda *_args: recent)
    monkeypatch.setattr(charts, "_higher_markup", lambda *_args: (None, []))
    client = TestClient(app)
    body = client.get("/chart/SBER/analysis", params={"tf":"8H", "period":"1y"}).json()
    window = client.get("/chart/SBER/figure", params={"tf":"8H", "period":"1y"}).json()
    assert body["scenario_panel"] is None and body["hypotheses"] == []
    assert body["recent_wave"]["candidate"]["current_wave"] == "3"
    assert not {"score", "targets", "estimate", "probability"} & body["recent_wave"]["candidate"].keys()
    assert body["figure"]["layout"]["meta"]["recent_in_window"] is True
    assert window["layout"]["meta"]["analysis_id"] == body["analysis_id"]
    assert window["layout"]["meta"]["recent_in_window"] is True
    assert any(trace["name"] == "Предварительная разметка" and trace["visible"] is False for trace in window["data"])
