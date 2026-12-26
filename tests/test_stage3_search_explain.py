from analysis.count_engine import publish_hypotheses
from analysis.models import WaveCount
from analysis.search_explain import explain_search


def _count(i):
    return WaveCount("SBER", "D", "intermediate", "impulse", "developing", "UP",
                     points=[{"idx": i, "confirmed_idx": i, "kind": "HIGH", "price": 10.0,
                              "timestamp": f"2026-12-{i+1:02}"}])


def test_counts_include_unchecked_recent_candidates(monkeypatch):
    import analysis.count_engine as engine
    import analysis.te_checklist as checklist
    monkeypatch.setattr(engine, "_refresh_structure", lambda *_args: None)
    monkeypatch.setattr(checklist, "apply_checklist", lambda item: item)
    candidates = [_count(i) for i in range(8)]
    swing = {"idx": 7, "confirmed_idx": 7, "kind": "HIGH", "price": 10.0}
    # Несколько разных вариантов могут оканчиваться в одной точке.
    for count in candidates[3:]:
        count.points[-1] = dict(candidates[7].points[-1])
    report = {}
    publish_hypotheses(candidates, [], None, None, last_price=10., limit=3,
                       inspect_cap=2, report=report, latest_swing=swing)
    assert report["inspected"] == 2
    assert report["recent_inspected"] == 2
    assert report["eligible_count"] == 8
    assert report["unchecked_count"] == 4
    assert report["recent_eligible_count"] == 5
    assert report["recent_unchecked_count"] == 3


def test_unknown_is_not_pass_and_rejected_reason_is_not_invented():
    count = _count(1)
    count.checklist_verdict = "open"
    count.checklist_items = [{"label": "Внутренняя структура", "result": "UNKNOWN"},
                             {"label": "Граница", "result": "PASS"}]
    report = {"eligible_count": 5, "unchecked_count": 2, "recent_unchecked_count": 1,
              "inspected": 2, "recent_inspected": 1,
              "inspect_cap": 12, "max_search_swings": 32, "max_skip_pivots": 3,
              "rejected_checked": [{"pattern": "impulse", "direction": "UP", "points": [],
                                    "checklist_items": [{"label": "Условие волны 2", "result": "FAIL"}],
                                    "rule_results": []},
                                   {"pattern": "zigzag", "direction": "DOWN", "points": [],
                                    "checklist_items": [], "rule_results": []}]}
    result = explain_search(report, [count])
    assert any("каждой очереди: 12" in line for line in result["lines"])
    assert any("до 32 экстремумов" in line and "до 3 пропусков" in line for line in result["lines"])
    assert any("Внутренняя структура: не проверено" in line for line in result["lines"])
    assert any("Граница: выполнено" in line for line in result["lines"])
    assert "Условие волны 2" in result["rejected"][0]
    assert "конкретная причина не сохранена" in result["rejected"][1]
    assert "вероятност" not in result["summary"]


def test_absent_report_remains_unknown():
    result = explain_search(None, [])
    assert not result["available"]
    assert "не сохранены" in result["summary"]


def test_report_survives_disk_cache_without_crossing_slices(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from analysis import analysis_cache_v2, jobs
    from web.routers import charts

    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    monkeypatch.setattr(jobs, "_JOBS", {})
    monkeypatch.setattr(jobs, "_RUNNING", {})
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: None)
    values = 100 + np.sin(np.arange(80) / 4) * 5
    frame = pd.DataFrame({"open": values, "high": values + 1, "low": values - 1,
                          "close": values, "volume": 10.},
                         index=pd.date_range("2026-09-01", periods=80, freq="D"))
    counts, higher, _found, _parent = charts.analyze_chart("SBER", frame, "D")
    explanation = charts._search_explanation("SBER", "D", frame, higher, counts)
    assert explanation["available"]
    assert any("Первичный поиск:" in line for line in explanation["primary_lines"])
    assert any("Порядок допущенных вариантов:" in line for line in explanation["rank_lines"])
    jobs._JOBS.clear()
    counts2, higher2, _found2, _parent2 = charts.analyze_chart("SBER", frame, "D")
    assert charts._search_explanation("SBER", "D", frame, higher2, counts2) == explanation
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] += 0.1
    assert not charts._search_explanation("SBER", "D", changed, higher2, counts2)["available"]


def test_primary_trace_records_real_gate_and_distinguishes_missing_reason():
    from analysis.corrections_te import evaluate_flat
    from analysis.search_trace import record_primary
    from analysis.swing_detector import SwingPoint

    points = [SwingPoint(idx=0, timestamp="2026-12-05", price=100., kind="LOW", confirmed_idx=0)]
    reason = []
    result = evaluate_flat(points, trace_reason=reason)
    assert result is None and "недостаточно точек" in reason[0]
    stats = {}
    record_primary(stats, "flat", result, points=points, none_reason=reason[0])
    bad = _count(1)
    bad.status = "invalid"
    bad.rule_results = [{"rule": "w2_holds_w1_start", "result": "FAIL"},
                        {"rule": "w3_exceeds_w1", "result": "FAIL"}]
    record_primary(stats, "impulse", bad, points=points)
    bad.rule_results = []
    record_primary(stats, "impulse", bad, points=points)
    assert stats["flat"]["no_model"][reason[0]] == 1
    assert stats["impulse"]["invalid"] == 2
    assert sum(stats["impulse"]["fail_rules"].values()) == 2
    assert stats["impulse"]["invalid_without_rule"] == 1
    assert stats["impulse"]["invalid_reasons"]["конкретная причина не сохранена"] == 1
    bad.invalidation_reason = "закрытая свеча нарушила цену отмены"
    record_primary(stats, "impulse", bad, points=points)
    assert stats["impulse"]["invalid_reasons"]["закрытая свеча после точки нарушила уровень отмены"] == 1


def test_rank_trace_records_recency_then_checklist_reversal(monkeypatch):
    import analysis.count_engine as engine
    import analysis.te_checklist as checklist
    from analysis.search_trace import rank_id
    monkeypatch.setattr(engine, "_refresh_structure", lambda *_args: None)
    monkeypatch.setattr(checklist, "apply_checklist", lambda item: item)
    old, recent = _count(0), _count(1)
    old.score, recent.score = 0.9, 0.1
    old.checklist_verdict, recent.checklist_verdict = "pass", "open"
    swing = {key: recent.points[-1][key] for key in ("idx", "confirmed_idx", "kind", "price")}
    report = {}
    selected = publish_hypotheses([old, recent], [], None, None, last_price=10., report=report, latest_swing=swing)
    steps = {step["stage"]: step["order"] for step in report["rank_shortlist_steps"]}
    assert steps["последний экстремум"] == [rank_id(recent), rank_id(old)]
    assert steps["чек-лист"] == [rank_id(old), rank_id(recent)]
    assert selected == [old, recent]
    from analysis.search_explain import _rank_lines
    report["rank_final_steps"] = [{"stage": "итог", "order": [rank_id(old), rank_id(recent)]}]
    report["rank_mode"] = "score"
    assert any("предпочтение варианту с пройденным чек-листом" in text for text in _rank_lines(report))


def test_recent_completed_impulse_is_checked_and_kept_as_alternative(monkeypatch):
    import analysis.count_engine as engine
    import analysis.te_checklist as checklist
    monkeypatch.setattr(engine, "_refresh_structure", lambda *_args: None)
    monkeypatch.setattr(checklist, "apply_checklist", lambda item: item)
    leading = [_count(i) for i in range(3)]
    complete = _count(3)
    complete.status = "complete"
    complete.checklist_verdict = "open"
    last = _count(4).points[-1]
    previous = complete.points[-1]
    swings = [{k: p[k] for k in ("idx", "confirmed_idx", "kind", "price")}
              for p in (last, previous)]
    report = {}
    result = publish_hypotheses(leading + [complete], [], None, None, last_price=10.,
                               limit=3, inspect_cap=2, completed_swings=swings, report=report)
    assert report["inspected"] == 2
    assert report["completed_inspected"] == 1
    assert complete in result and complete.role == "alternate"
    assert result[0] in leading
    assert len(result) <= 3


def test_recent_completed_queue_does_not_show_failed_or_stale(monkeypatch):
    import analysis.count_engine as engine
    import analysis.te_checklist as checklist
    monkeypatch.setattr(engine, "_refresh_structure", lambda *_args: None)
    monkeypatch.setattr(checklist, "apply_checklist", lambda item: item)
    leading = [_count(i) for i in range(3)]
    failed, stale = _count(3), _count(4)
    failed.status = stale.status = "complete"
    failed.checklist_verdict = "fail"
    swing = {k: failed.points[-1][k] for k in ("idx", "confirmed_idx", "kind", "price")}
    report = {}
    result = publish_hypotheses(leading + [failed, stale], [], None, None, last_price=10.,
                               limit=3, completed_swings=[swing], report=report)
    assert failed not in result and stale not in result
    assert report["completed_inspected"] == 1


def test_recent_completed_swings_excludes_ambiguous_previous_candle():
    from analysis.count_engine import _recent_completed_swings
    from analysis.swing_detector import SwingPoint
    points = [SwingPoint(1, "2026-12-01", 10., "LOW", 3),
              SwingPoint(1, "2026-12-01", 12., "HIGH", 3),
              SwingPoint(4, "2026-12-04", 9., "LOW", 6)]
    assert _recent_completed_swings(points) == []
