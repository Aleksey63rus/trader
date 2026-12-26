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
    jobs._JOBS.clear()
    counts2, higher2, _found2, _parent2 = charts.analyze_chart("SBER", frame, "D")
    assert charts._search_explanation("SBER", "D", frame, higher2, counts2) == explanation
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] += 0.1
    assert not charts._search_explanation("SBER", "D", changed, higher2, counts2)["available"]
