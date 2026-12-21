"""Сравнение различает отсутствие сценария и изменение существующей карточки."""
from research.compare_fib_guide_revision import compare


def payload(*, wave="3", state="developing", scenario=None):
    return {
        "hypotheses": [{"pattern": "impulse", "direction": "UP", "status": state,
                        "current_wave": wave, "current_wave_status": state, "points": []}],
        "scenario_panel": {"scenarios": [] if scenario is None else [scenario]},
    }


def test_missing_scenario_is_reported_instead_of_a_zero_or_an_error():
    before = payload(scenario={"wave": "3", "direction": "up", "status": "diagnostic"})
    after = payload(wave=None, state="unlabeled")
    result = compare(before, after)
    assert result["primary_wave_changed"] and result["primary_scenario_changed"]
    assert result["old_scenarios"] == 1 and result["new_scenarios"] == 0
    assert result["new_primary_scenario"] is None
    assert result["new_primary_wave"]["status"] == "unlabeled"


def test_unchanged_empty_panel_is_not_a_changed_scenario():
    before = payload(wave=None, state="unlabeled")
    after = payload(wave=None, state="unlabeled")
    result = compare(before, after)
    assert not result["primary_wave_changed"]
    assert not result["selection_changed"]
    assert not result["primary_scenario_changed"]
