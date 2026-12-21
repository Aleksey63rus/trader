from analysis.impulse_te import search_impulses
from analysis.swing_detector import SwingPoint
from research.count_search_space import raw_sequence_counts


def test_sequence_counter_matches_real_search_before_rule_filtering():
    values = [100, 120, 110, 140, 125, 150, 130, 160]
    points = [SwingPoint(i, i, price, "LOW" if i % 2 == 0 else "HIGH", i) for i, price in enumerate(values)]
    report = {}
    search_impulses(points, None, report=report)
    counts = raw_sequence_counts(points, max_skip=5)
    assert sum(counts.values()) == report["candidates_checked"]
    assert counts[1] == len(points)


def test_sequence_counter_does_not_assume_every_point_alternates():
    points = [SwingPoint(i, i, 100 + i, kind, i) for i, kind in enumerate(["LOW", "LOW", "HIGH", "HIGH"])]
    assert raw_sequence_counts(points, max_skip=5) == {1: 4, 2: 4, 3: 0, 4: 0, 5: 0, 6: 0}
