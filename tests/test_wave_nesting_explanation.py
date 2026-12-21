from analysis.models import WaveCount
from web.wave_nesting import explain_nesting


def wave(timeframe, direction, pattern, current_wave, dates, *, status="developing"):
    result = WaveCount("TEST", timeframe, "minor", pattern, status, direction, current_wave=current_wave)
    result.points = [{"timestamp": day, "price": 100 + index} for index, day in enumerate(dates)]
    return result


def test_correction_can_have_opposite_direction_and_compatible_role():
    parent = wave("D", "UP", "impulse", "2", ["2026-11-01", "2026-11-10"])
    child = wave("4H", "DOWN", "impulse", "3", ["2026-11-11", "2026-11-15"])
    result = explain_nesting(child, parent)
    assert result == {"time": "compatible", "direction": "compatible", "role": "compatible", "structure": "unknown"}


def test_role_is_not_guessed_when_time_or_direction_does_not_fit():
    parent = wave("D", "UP", "impulse", "2", ["2026-11-01", "2026-11-10"])
    child = wave("4H", "DOWN", "impulse", "3", ["2026-11-09", "2026-11-15"])
    result = explain_nesting(child, parent)
    assert result["time"] == "incompatible" and result["direction"] == "compatible"
    assert result["role"] == result["structure"] == "unknown"


def test_triangle_in_second_wave_has_incompatible_role():
    parent = wave("D", "UP", "impulse", "2", ["2026-11-01", "2026-11-10"])
    child = wave("4H", "DOWN", "triangle", "E", ["2026-11-11", "2026-11-15"])
    result = explain_nesting(child, parent)
    assert result["time"] == result["direction"] == "compatible"
    assert result["role"] == "incompatible" and result["structure"] == "unknown"


def test_missing_child_or_invalid_parent_never_confirms_structure():
    child = wave("4H", "UP", "impulse", "3", [])
    parent = wave("D", "UP", "impulse", "1", [], status="invalid")
    assert all(value == "unknown" for value in explain_nesting(child, parent).values())
    assert all(value == "unknown" for value in explain_nesting(None, parent).values())
