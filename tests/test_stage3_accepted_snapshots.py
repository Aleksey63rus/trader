from analysis import count_engine
from analysis.models import WaveCount


def test_checked_pool_is_saved_before_three_item_selection(monkeypatch):
    import analysis.te_checklist as checklist
    monkeypatch.setattr(count_engine, "_refresh_structure", lambda *_: None)
    monkeypatch.setattr(checklist, "apply_checklist", lambda item: item)
    terminal = {"idx": 10, "confirmed_idx": 10, "kind": "HIGH", "price": 20., "timestamp": "2026-12-20"}
    candidates = []
    for i in range(7):
        start = {"idx": i, "confirmed_idx": i, "kind": "LOW", "price": float(10+i), "timestamp": f"2026-12-{i+1:02}"}
        c = WaveCount("SBER", "D", "intermediate", "impulse", "developing", "UP", points=[start, dict(terminal)])
        c.checklist_verdict = "fail" if i == 3 else "open"
        candidates.append(c)
    report = {}
    selected = count_engine.publish_hypotheses(candidates, [], None, None, last_price=20., limit=3,
                                               inspect_cap=12, report=report, latest_swing=terminal)
    saved = report["accepted_before_context"]
    assert len(selected) == 3
    assert len(saved) == 6
    assert all(item["checklist_verdict"] == "open" and item["role"] == "unranked" for item in saved)
    assert all(not item["structure_confirmed"] for item in saved)
    assert all(item["points"][0]["idx"] != 3 for item in saved)
    from analysis.search_explain import explain_search
    view = explain_search(report, selected)
    assert len(view["checked_alternatives"]) == 6
    assert any("максимум" in line for line in view["checked_alternatives"][0]["lines"])
    assert "Форма развивается" in view["checked_alternatives"][0]["lines"][0]
    assert all("не подтверждено" in item["lines"][0] for item in view["checked_alternatives"])
    assert all("вероятност" not in " ".join(item["lines"]) for item in view["checked_alternatives"])
    assert all("score" not in item["record"] and "points" in item["record"] for item in view["checked_alternatives"])
    # Снимок независим от последующих изменений показанного варианта.
    selected[0].points[0]["price"] = 999.
    assert all(item["points"][0]["price"] != 999. for item in saved)


def test_checked_pool_survives_disk_cache(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from analysis import analysis_cache_v2, jobs
    from web.routers import charts
    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    monkeypatch.setattr(jobs, "_JOBS", {})
    monkeypatch.setattr(jobs, "_RUNNING", {})
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_: None)
    values = 100 + np.sin(np.arange(80) / 4) * 5
    frame = pd.DataFrame({"open": values, "high": values + 1, "low": values - 1,
                          "close": values, "volume": 10.},
                         index=pd.date_range("2026-09-01", periods=80, freq="D"))
    charts.analyze_chart("SBER", frame, "D")
    key = charts._analysis_key("SBER", "D", frame, higher=None)
    first = charts.job_status(key)["result"]["extra"]["_search_report"]["accepted_before_context"]
    assert first
    jobs._JOBS.clear()
    charts.analyze_chart("SBER", frame, "D")
    again = charts.job_status(key)["result"]["extra"]["_search_report"]["accepted_before_context"]
    assert again == first
