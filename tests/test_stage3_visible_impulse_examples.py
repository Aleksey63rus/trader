"""Искусственные примеры видимого счёта; не рыночные эталоны."""
import pytest
from analysis.impulse_te import evaluate_impulse
from analysis.swing_detector import SwingPoint
from analysis.visible_count import visible_wave_count


def _point(idx, price, kind):
    return SwingPoint(idx=idx, timestamp=idx, price=price, kind=kind, confirmed_idx=idx)


@pytest.mark.parametrize("extra, expected, status", [(6, 11, "developing"), (8, 13, "complete"),
                                                     (10, 15, "developing"), (12, 17, "complete")])
def test_completed_impulse_respects_visible_count(extra, expected, status):
    points = [_point(0, 100., "LOW"), _point(8, 120., "HIGH"), _point(16, 110., "LOW"),
              _point(40, 150., "HIGH"), _point(48, 130., "LOW"), _point(56, 160., "HIGH")]
    middle = [_point(17+i, 125. + i/4 if i % 2 == 0 else 120. + i/4,
                     "HIGH" if i % 2 == 0 else "LOW") for i in range(extra)]
    swings = points[:3] + middle + points[3:]
    count = evaluate_impulse(points, swings, None, developing_tail=False)
    assert visible_wave_count(points, swings) == expected
    assert count is not None and count.status == status
    assert not count.structure_confirmed
