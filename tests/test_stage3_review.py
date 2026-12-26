"""Проверки воспроизводимости срезов и границ отчёта на искусственных рядах."""
import json
from copy import deepcopy

import pandas as pd
import pytest

from analysis.models import WaveCount
from analysis.search_trace import rank_id
from analysis.wave_chain import prior_chain
from config import LOOKBACK
from research import stage3_review as review
from research.stage3_evidence import prove_first, queue_map
from research.stage3_links import confirm, prove_join, within_pool


def daily(n=70):
    values = [[12., 14., 10., 13., 23.] for _ in range(n)]
    return pd.DataFrame(values, columns=review.FIELDS, index=pd.date_range("2026-05-01", periods=n, name="ts"))


def point(df, i, kind):
    return dict(idx=i, confirmed_idx=i + LOOKBACK, kind=kind, timestamp=str(df.index[i]),
                price=float(df[kind.lower()].iloc[i]))


def wave(df, i=0):
    points = [point(df, i + j, kind) for j, kind in enumerate(["LOW", "HIGH", "LOW", "HIGH"])]
    return WaveCount("SBER", "D", "intermediate", "zigzag", "complete", "UP", points=points)


def test_confirmation_checks_price_stamp_type_and_delay():
    df = daily()
    df.iloc[15, 1] = 24.
    p = point(df, 15, "HIGH")
    j = p["confirmed_idx"]
    assert confirm(p, df.iloc[:j + 1]) == str(df.index[j].date())
    prove_first({(15, "HIGH")}, df.reset_index(names="datetime"))
    with pytest.raises(ValueError):
        confirm(p, df.iloc[:j])
    for update in (dict(price=25), dict(kind="LOW"), dict(confirmed_idx=j-1), dict(timestamp="2026-01-01")):
        with pytest.raises(ValueError):
            confirm({**p, **update}, df)


@pytest.mark.parametrize("with_weekend", [True, False])
def test_replay_sunday_and_later_prices(with_weekend):
    df = daily()
    if not with_weekend:
        df = df.loc[df.index.day_of_week < 5]
    p, w, stamp = review.inputs(df, "GAZP", "2026-06-19", "a")
    p2, w2, sunday = review.inputs(df, "GAZP", "2026-06-21", "a")
    assert len(p2) - len(p) == (2 if with_weekend else 0)
    assert len(w2) == len(w) + 1
    assert stamp["week_end"] == "2026-06-14" and sunday["week_end"] == "2026-06-21"
    assert review.digest(stamp) != review.digest(sunday)
    future = review.perturb(df, "2026-06-21")
    new, weeks, repeat = review.inputs(future, "GAZP", "2026-06-21", "a")
    assert repeat == sunday and p2.equals(new) and w2.equals(weeks)


def test_invalid_join_and_wrong_direction_in_time_are_refused():
    df = daily()
    previous, current = wave(df), wave(df, 3)
    current.points = [point(df, i, kind) for i, kind in enumerate(["HIGH", "LOW", "HIGH", "LOW"], 3)]
    prove_join(previous, current, df)
    for replacement in [point(df, 3, "LOW"), point(df, 4, "HIGH"), dict(point(df, 3, "HIGH"), price=15)]:
        altered = deepcopy(current)
        altered.points[0] = replacement
        with pytest.raises(ValueError):
            prove_join(previous, altered, df)
    current.points[2] = current.points[1]
    with pytest.raises(ValueError):
        prove_join(previous, current, df)


def test_bucketed_walk_preserves_production_order(monkeypatch):
    import analysis.te_checklist as checklist
    monkeypatch.setattr(checklist, "evaluate_checklist", lambda _: {"verdict": "open"})
    df = daily()
    previous, current = wave(df), wave(df, 3)
    current.points[0] = previous.points[-1]
    equal = deepcopy(previous)
    equal.points[1]["price"] += 1
    items = [wave(df, 5), equal, previous]
    links, stop, _ = within_pool(current, items)
    assert links == prior_chain(current, items) == [equal]
    assert stop == "no_match"


def test_queue_is_recovered_from_actual_trace_and_fails_closed():
    df = daily()
    blocked, base, skipped, later = [wave(df, i) for i in range(4)]
    blocked.overlap_exception = True
    report = dict(inspected=1, recent_inspected=1, completed_inspected=0,
                  rank_preliminary={rank_id(base): {"position": 2}, rank_id(later): {"position": 4}},
                  latest_swing=later.points[-1], completed_swings=[], eligible_count=3, unchecked_count=1,
                  accepted_before_context=[base], rejected_checked=[later])
    assert queue_map([blocked, base, skipped, later], report) == {2: "основная", 4: "последняя точка"}
    with pytest.raises(ValueError):
        queue_map([blocked, skipped, base, later], report)
    report["unchecked_count"] = 0
    with pytest.raises(ValueError):
        queue_map([blocked, base, skipped, later], report)


def test_freeze_never_replaces_input_and_detects_changed_source(tmp_path, monkeypatch):
    folder = tmp_path / "review"
    monkeypatch.setattr(review, "DATES", ("2026-06-21",))
    monkeypatch.setattr(review, "market_db_path", lambda s: s)
    monkeypatch.setattr(review, "read_timeframe", lambda *_: daily().assign(source="ISS candles interval 24"))
    review.freeze(folder)
    with pytest.raises(FileExistsError):
        review.freeze(folder)
    frame, meta = review.load_input(folder, "SBER")
    assert len(frame) == meta["markets"]["SBER"]["bars"]
    path = folder / "SBER.json"
    saved = json.loads(path.read_bytes())
    saved["sources"][0] = "unknown"
    path.write_bytes(review.encode(saved))
    with pytest.raises(ValueError, match="целостность"):
        review.load_input(folder, "SBER")


def test_result_hash_covers_all_models_and_order():
    df = daily()
    result = {"counts": [wave(df)], "found": [wave(df), wave(df, 1)], "higher_count": None,
              "extra": {"report": {"unchecked_count": 1}}}
    original = review.result_hash(result)
    result["found"].reverse()
    assert review.result_hash(result) != original
    result["found"].reverse()
    result["extra"]["report"]["unchecked_count"] = 0
    assert review.result_hash(result) != original


def test_existing_evidence_cannot_be_silently_replaced(tmp_path):
    path = tmp_path / "case.json"
    record = {"date": "2026-07-27", "models": [4, 49, 3]}
    review.preserve(path, record)
    review.preserve(path, record)
    with pytest.raises(ValueError, match="отличается"):
        review.preserve(path, {**record, "models": []})
    assert json.loads(path.read_bytes()) == record
