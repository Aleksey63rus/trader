"""Границы коррекции, сравнительный отбор и непрерывность прошлых моделей."""
from copy import deepcopy
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pandas as pd
import pytest

from analysis.corrections_te import (
    evaluate_double_zigzag, evaluate_flat, evaluate_regular_flat, evaluate_triangle, evaluate_zigzag,
)
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint
from analysis.versions import current_versions
from analysis.wave_chain import _complete
from config import LOOKBACK
from research import stage3_trials as trials
from research.stage3_review import digest, preserve
from web import wave_review, wave_trials as w
from web.routers import charts


def swings(prices):
    return [SwingPoint(idx=i * 10, price=value, timestamp=i * 10, kind="LOW" if i % 2 else "HIGH",
                       confirmed_idx=i * 10 + LOOKBACK) for i, value in enumerate(prices)]


@pytest.mark.parametrize(("builder", "prices"), [
    (evaluate_zigzag, [150, 120, 140, 100]),
    (evaluate_double_zigzag, [150, 120, 140, 100]),
    (evaluate_flat, [150, 130, 155, 120]),
    (evaluate_flat, [150, 130, 155, 135]),
    (evaluate_regular_flat, [150, 130, 149, 131]),
])
def test_correction_ends_at_c_or_y_even_when_triangle_search_goes_on(builder, prices):
    points = swings(prices + [145, 90])
    valid = builder(points[:4])
    assert valid.status == "complete" and valid.points[-1]["idx"] == 30
    for length in (5, 6):
        reason = []
        assert builder(points[:length], trace_reason=reason) is None
        assert "лишние" in reason[0]
    valid.points.extend([{"idx": 40}, {"idx": 50}])
    assert not _complete(valid)


def test_all_triangle_points_and_unfinished_correction_preserved():
    points = swings([160, 140, 155, 145, 152, 148])
    assert len(evaluate_triangle(points, atr=2).points) == 6
    assert evaluate_zigzag(points[:3]).status == "developing"


@pytest.fixture
def daily():
    return pd.DataFrame({"open": 11., "high": 14., "low": 10., "close": 12., "volume": 120.},
                        index=pd.date_range("2026-05-01", periods=60, name="ts"))


def model(df, start, pattern="zigzag", *, inner=None, score=.5):
    middle = inner or (start + 1, start + 2)
    points = [{"idx": i, "timestamp": str(df.index[i]), "confirmed_idx": i + LOOKBACK,
               "kind": "HIGH" if i % 2 else "LOW", "price": 14. if i % 2 else 10.}
              for i in (start, *middle, start + 9)]
    return WaveCount("SBER", "D", "intermediate", pattern, "complete", "DOWN" if start % 2 else "UP",
                     points=points, current_wave_status="complete", score=score, checklist_verdict="open",
                     rule_results=[{"rule": "c_passes_a_end", "result": "PASS"}])


def test_keep_equivalent_evidence_and_preserve_order_for_same_end(daily):
    a, b, d = model(daily, 2), model(daily, 9), model(daily, 9, inner=(12, 13))
    counts = [a, b, d]
    saved = deepcopy(counts)
    assert w.rank_trial(counts) == {"guarded": 1, "fresh": 1, "reasons": ["", "", ""]}
    assert counts == saved
    a.structure_confirmed = True
    assert w.rank_trial(counts)["guarded"] == 0
    d.structure_confirmed = True
    assert w.rank_trial(counts)["guarded"] == 2
    d.rule_results[0]["result"] = "UNKNOWN"
    assert w.rank_trial(counts)["guarded"] == 0


@pytest.mark.parametrize(("field", "value"), [
    ("pattern", "double_zigzag"), ("status", "developing"), ("checklist_verdict", "pass")
])
def test_date_alone_cannot_change_type_completion_or_checklist(daily, field, value):
    main, other = model(daily, 3), model(daily, 15)
    setattr(other, field, value)
    trial = w.rank_trial([main, other])
    assert trial["fresh"] == 1 and trial["guarded"] == 0 and trial["reasons"][1]


def test_unknown_x_cannot_support_a_positive_checklist(daily):
    m = model(daily, 3, "double_zigzag")
    m.structure_confirmed, m.checklist_verdict = True, "pass"
    assert w.supported(m)
    m.rule_results.append({"rule": "x_is_correction", "result": "UNKNOWN"})
    assert not w.supported(m)
    m.rule_results[-1]["result"] = "FAIL"
    with pytest.raises(ValueError):
        w.rank_trial([m])


def test_extra_pool_is_bounded_and_deduplicated_at_both_anchors(daily):
    primary = model(daily, 3)
    ref = model(daily, 12)
    fresh = model(daily, 18)
    fresh.status = "developing"
    alt = model(daily, 12, inner=(15, 16))
    other = model(daily, 12, "double_zigzag")
    seen = model(daily, 12, "expanded_flat")
    bad = model(daily, 12, "regular_flat")
    bad.points[0]["price"] += 1
    bad_time = model(daily, 12, "running_flat")
    bad_time.points[-1]["confirmed_idx"] += 1
    pool = [ref, alt, other, deepcopy(other), seen, bad, bad_time, model(daily, 12, "complex_zigzag")]
    saved = deepcopy(pool)
    anchor, picks, total = w.supplemental([primary, ref, fresh], pool, {5}, limit=1)
    assert anchor is ref and picks == [(3, other)] and total == 2
    assert w.supplemental([ref], pool, {5})[1] == [(3, other), (2, alt)]
    assert w.supplemental([fresh], pool, {}) == (None, [], 0)
    assert pool == saved


def inspect(daily, monkeypatch, found):
    def verify(m, *_):
        if m.score > .7:
            m.rule_results = [{"rule": "c_internal", "result": "FAIL"}]
    monkeypatch.setattr(w, "_refresh_structure", verify)
    monkeypatch.setattr(w, "apply_checklist", lambda item: item)
    monkeypatch.setattr(w, "_complete", lambda item: True)
    monkeypatch.setattr(wave_review, "_complete", lambda item: True)
    return w.Inspection(daily, found)


def test_first_refusal_and_strict_first_even_if_flexible_model_scores_more(daily, monkeypatch):
    main, broken, replacement = model(daily, 20), model(daily, 11, score=.9), model(daily, 11, inner=(14, 15))
    shifted = model(daily, 9, score=.6)
    shifted.points[-1] = deepcopy(main.points[0])
    pool = [broken, shifted, replacement, model(daily, 2), model(daily, 0)]
    saved = deepcopy(pool)
    check = inspect(daily, monkeypatch, pool)
    assert check.chain(main, "original")["stop"] == "rejected"
    for mode in ("exact", "flex"):
        result = check.chain(main, mode)
        assert result["attempts"] == 1 and len(result["links"]) == 2
        assert result["links"][0] == replacement and not result["breaks"][0]["shifted"]
        assert result["edge"] == str(daily.index[2].date())
    assert pool == saved


def test_shifted_start_rebuilds_the_rest_of_chain_without_jump(daily, monkeypatch):
    main, broken, other = model(daily, 20), model(daily, 11, score=.9), model(daily, 9)
    other.points[-1] = deepcopy(main.points[0])
    check = inspect(daily, monkeypatch, [broken, other, model(daily, 0), model(daily, 2)])
    assert check.chain(main, "exact")["stop"] == "no_replacement"
    trial = check.chain(main, "flex")
    assert trial["breaks"][0]["shifted"] and trial["stop"] == "edge"
    assert [m.points[0]["idx"] for m in trial["links"]] == [9, 0]


@pytest.mark.parametrize("invalid", [{"price": 14}, {"kind": "HIGH"}, {"confirmed_idx": 65},
                                     {"timestamp": "2026-05-05"}, {"idx": 22}])
def test_bad_endpoint_never_repairs_a_gap(daily, monkeypatch, invalid):
    main, broken, other = model(daily, 20), model(daily, 11, score=.9), model(daily, 11)
    other.points[-1].update(invalid)
    check = inspect(daily, monkeypatch, [broken, other])
    assert not check.chain(main, "flex")["links"]
    with pytest.raises(ValueError):
        check.check(other)


def test_repair_budget_stops_before_extra_candidate(daily, monkeypatch):
    monkeypatch.setattr(w, "REPAIR_LIMIT", 1)
    check = inspect(daily, monkeypatch, [model(daily, 11, score=x) for x in (.9, .8, .7)])
    path = check.chain(model(daily, 20), "flex")
    assert not path["links"] and path["attempts"] == 1 and path["stop"] == "limit"

def test_route_requires_matching_finished_d_analysis(daily, monkeypatch):
    app = FastAPI()
    app.include_router(charts.router)
    client = TestClient(app)
    monkeypatch.setattr(charts, "_load", lambda *args: (daily, "D"))
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *args: None)
    monkeypatch.setattr(charts, "_analysis_view_id", lambda *args: "a" * 64)
    monkeypatch.setattr(charts, "_analysis_key", lambda *args, **kwargs: "abc")
    state = {"status": "running"}
    monkeypatch.setattr(charts, "job_status", lambda key: state)
    route = "/chart/SBER/wave-trials?analysis_id="
    assert client.get(route + "???").status_code == 422
    assert client.get(route + "b" * 64).status_code == 409
    valid = route + "a" * 64
    assert client.get(valid).status_code == 409
    assert client.get(valid.replace("SBER", "NOTHERE")).status_code == 404
    state.update(status="done", result={"counts": [1], "found": [1], "extra": {}})
    assert client.get(valid).status_code == 409
    state["result"]["extra"]["_search_report"] = {"used": True}
    monkeypatch.setattr(w, "build_case", lambda *args, **kwargs: {**kwargs, "note": "</script><b>unsafe</b>"})
    response = client.get(valid)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert "</script><b>unsafe" not in response.text
    assert 'id="payload"' in response.text and "С графика" in response.text


def test_archive_hash_verifies_the_bytes_of_numbered_links(tmp_path, monkeypatch):
    monkeypatch.setattr(trials, "SYMBOLS", ["SBER"])
    monkeypatch.setattr(trials, "DATES", ("2026-09-16",))
    monkeypatch.setattr(trials, "CONTROLS", ())
    (tmp_path / "cases").mkdir()
    case = {"policy": w.POLICY, "day": "2026-09-16", "series": "base", "symbol": "SBER",
            "links": {8: "one", 13: "two"}}
    key = "SBER_2026-09-16"
    file = tmp_path / "cases" / (key + ".json")
    preserve(file, case)
    preserve(tmp_path / "proof.json", {"hashes": {key: digest(case)}, "versions": current_versions(),
                                        "repeat": True, "policy": w.POLICY})
    trials.assemble(tmp_path)
    assert "Проверка волнового анализа" in (tmp_path / "index.html").read_text(encoding="utf-8")
    changed = json.loads(file.read_bytes())
    changed["links"]["8"] = "other"
    file.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError):
        trials.assemble(tmp_path)


def test_same_daily_bars_different_weekly_boundary(daily, monkeypatch):
    # В воскресенье нет торгов. Срез после закрытия недели отличается от пятницы.
    frame = daily.loc[~daily.index.day_of_week.isin([5, 6])]
    monkeypatch.setattr(charts, "load_chart_frame", lambda *_args, **_kwargs: frame)
    monkeypatch.setattr("analysis.derived_periods.enabled", lambda: False)
    friday, sunday, during, monday = [
        charts._load("SBER", "D", d)[0] for d in
        ("2026-06-19", "2026-06-21", "2026-06-21 23:59", "2026-06-22 11:00")]
    assert friday.equals(sunday) and during.equals(monday) and sunday.equals(monday)
    assert "chart_daily_cutoff" not in frame.attrs
    weeks = [charts._higher_timeframe("SBER", "D", df) for df in (friday, sunday, during, monday)]
    assert weeks[0].equals(weeks[2]) and weeks[1].equals(weeks[3])
    assert weeks[0].index[-1] == pd.Timestamp("2026-06-14")
    assert weeks[1].index[-1] == pd.Timestamp("2026-06-21")
    assert charts._analysis_key("SBER", "D", friday) != charts._analysis_key("SBER", "D", sunday)


def test_remainder_must_repeat_without_changing_the_source(monkeypatch, tmp_path):
    job = tmp_path / "base", tmp_path, "base", "SBER", "2026-06-03", False
    seen = []

    def remainder_run(task, *, remainder):
        assert task[:-1] == job[:-1] and remainder
        seen.append(task[-1])
        return [{"n": 115 if not task[-1] else 116}]

    monkeypatch.setattr(trials, "run", remainder_run)
    with pytest.raises(ValueError, match="Повтор изменил остаток"):
        trials.check_remainder(job)
    assert seen == [False, True]
