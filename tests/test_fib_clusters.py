"""Кластеры учитывают построения, а не число коэффициентов одной сетки."""
from __future__ import annotations

import pytest

from analysis.corrections_te import _targets_for
from analysis.fib_te import FibLevel, build_clusters, cluster_span_ok
from analysis.impulse_te import _guidelines, _targets
from analysis.swing_detector import SwingPoint


def level(name, measurement, price):
    return FibLevel(name, measurement, price)


def point(index, price, kind):
    return SwingPoint(idx=index, timestamp=index, price=price, kind=kind, confirmed_idx=index)


def test_one_construction_cannot_form_a_cluster_on_its_own():
    levels = [level("a_1", "a", 100), level("a_2", "a", 100.1)]
    assert build_clusters(levels, 1) == []


def test_later_level_of_same_construction_can_meet_another_construction():
    levels = [level("a_1", "a", 100), level("a_2", "a", 102), level("b_1", "b", 102.1)]
    clusters = build_clusters(levels, 0.2)
    assert len(clusters) == 1
    assert clusters[0]["measurements"] == ["a", "b"]
    assert [item["id"] for item in clusters[0]["levels"]] == ["a_2", "b_1"]


def test_multiple_levels_count_once_but_remain_visible_in_cluster():
    levels = [level("a_1", "a", 100), level("a_2", "a", 100.1), level("b_1", "b", 100.05)]
    clusters = build_clusters(levels + [levels[0]], 0.2)
    assert len(clusters) == 1
    assert clusters[0]["hits"] == 2
    assert len(clusters[0]["levels"]) == 3


def test_same_pair_of_constructions_can_form_two_separate_zones():
    levels = [level("a_1", "a", 100), level("b_1", "b", 100.1),
              level("a_2", "a", 105), level("b_2", "b", 105.1)]
    clusters = build_clusters(levels, 0.2)
    assert len(clusters) == 2
    assert [(c["low"], c["high"]) for c in clusters] == [(100, 100.1), (105, 105.1)]


def test_chain_is_not_one_wide_cluster_and_boundary_is_inclusive():
    levels = [level("a", "a", 100), level("b", "b", 100.8), level("c", "c", 101.6)]
    clusters = build_clusters(levels, 1)
    assert [c["measurements"] for c in clusters] == [["a", "b"], ["b", "c"]]
    assert cluster_span_ok([100.1, 100.2], 0.1)
    assert len(build_clusters([level("a", "a", 100.1), level("b", "b", 100.2)], 0.1)) == 1
    assert not cluster_span_ok([100.1, 100.20001], 0.1)


def test_rounding_allowance_cannot_turn_far_apart_large_prices_into_a_cluster():
    levels = [level("a", "a", 1e16), level("b", "b", 1e16 + 2)]
    assert not cluster_span_ok([item.price for item in levels], 0.1)
    assert build_clusters(levels, 0.1) == []


def test_mirror_and_input_order_preserve_cluster_membership():
    levels = [level("a1", "a", 100), level("a2", "a", 101), level("b1", "b", 101.1),
              level("c1", "c", 101.15), level("d1", "d", 103)]
    original = build_clusters(levels, 0.2)
    mirror = build_clusters([level(x.id, x.measurement, 300 - x.price) for x in reversed(levels)], 0.2)
    assert {frozenset(x["id"] for x in c["levels"]) for c in original} == {
        frozenset(x["id"] for x in c["levels"]) for c in mirror
    }
    assert original[0]["low"] == pytest.approx(300 - mirror[0]["high"])
    assert original[0]["high"] == pytest.approx(300 - mirror[0]["low"])


@pytest.mark.parametrize("prices,kinds", [
    ([150, 130, 140, 100], ["HIGH", "LOW", "HIGH", "LOW"]),
    ([150, 170, 160, 200], ["LOW", "HIGH", "LOW", "HIGH"]),
])
def test_zigzag_projection_ratios_are_one_construction(prices, kinds):
    points = [point(i * 10, price, kind) for i, (price, kind) in enumerate(zip(prices, kinds))]
    targets = _targets_for("zigzag", points, atr=12)
    levels = [item for item in targets if item["kind"] == "level"]
    assert len(levels) == 3
    assert len({item["measurement"] for item in levels}) == 1
    assert not [item for item in targets if item["kind"] == "cluster"]


def test_impulse_groups_ratios_by_actual_anchors():
    points = [point(0, 100, "LOW"), point(10, 120, "HIGH"), point(20, 110, "LOW"),
              point(30, 150, "HIGH"), point(40, 135, "LOW")]
    targets = _targets(points, "UP", atr=15)
    levels = {item["id"]: item for item in targets if item["kind"] == "level"}
    assert levels["w2_ret_500"]["measurement"] == levels["w2_ret_618"]["measurement"]
    assert levels["w3_ext_1618"]["measurement"] == levels["w3_ext_2618"]["measurement"]
    assert levels["w3_ext_1618"]["measurement"] != levels["w5_ext_1618"]["measurement"]
    assert levels["w5_ext_618"]["measurement"] != levels["w5_from_03_618"]["measurement"]
    for cluster in (item for item in targets if item["kind"] == "cluster"):
        assert cluster["hits"] == len({item["measurement"] for item in cluster["levels"]}) >= 2


def test_invalid_width_and_invalid_level_do_not_create_clusters():
    levels = [level("a", "a", 100), level("b", "b", 101)]
    assert build_clusters(levels, float("inf")) == []
    assert build_clusters(levels, 0) == []
    with pytest.raises(ValueError):
        build_clusters(levels + [level("bad", "", 100)], 2)


def test_single_level_is_not_scored_as_a_cluster():
    points = [point(0, 100, "LOW"), point(10, 120, "HIGH"), point(20, 110, "LOW")]
    targets = [{"kind": "level", "id": "single", "measurement": "a", "price": 110}]
    guidelines, score, coverage = _guidelines(points, "UP", targets, None, 5)
    assert guidelines[0] == {"name": "fib_cluster", "result": "UNKNOWN"}
    assert score is None and coverage == 0


@pytest.mark.parametrize("atr,expected", [(5, "FAIL"), (None, "UNKNOWN"), (0, "UNKNOWN"), (float("inf"), "UNKNOWN")])
def test_no_cluster_is_known_only_when_constructions_and_width_are_available(atr, expected):
    points = [point(0, 100, "LOW"), point(10, 120, "HIGH"), point(20, 110, "LOW")]
    targets = [
        {"kind": "level", "id": "first", "measurement": "a", "price": 100},
        {"kind": "level", "id": "second", "measurement": "b", "price": 120},
    ]
    guidelines, _, _ = _guidelines(points, "UP", targets, None, atr)
    assert guidelines[0] == {"name": "fib_cluster", "result": expected}


@pytest.mark.parametrize("price,expected", [(100.1, "PASS"), (101.0, "FAIL")])
def test_only_a_real_cluster_can_be_scored(price, expected):
    points = [point(0, 90, "LOW"), point(10, price, "HIGH")]
    targets = [{"kind": "cluster", "low": 100.0, "high": 100.2}]
    guidelines, _, _ = _guidelines(points, "UP", targets, None, 5)
    assert guidelines[0] == {"name": "fib_cluster", "result": expected}


def test_old_research_cannot_be_overwritten_with_new_rules(tmp_path, monkeypatch):
    import research.run_stage_e as stage_e
    import research.run_stage_e1 as stage_e1

    for module in (stage_e, stage_e1):
        target = tmp_path / module.__name__.split(".")[-1]
        # Защищён исходный каталог. Отдельная папка разрешена для новой версии.
        assert module.OUT.resolve() == module.ORIGINAL_OUT.resolve()
        monkeypatch.setattr(module, "ORIGINAL_OUT", target)
        monkeypatch.setattr(module, "OUT", target)
        with pytest.raises(RuntimeError, match="прежней версии"):
            module.save_result({"symbol": "TEST", "episodes": []})
        assert not target.exists()


@pytest.mark.parametrize("name", ["control_stage_e", "inventory_markets", "validate_stage_e1", "verify_stage_e"])
def test_archived_research_reports_cannot_be_overwritten(name):
    from importlib import import_module

    module = import_module(f"research.{name}")
    with pytest.raises(RuntimeError, match="прежней версии"):
        module.main()
