"""Episode evaluation keeps primary and cluster outcomes separate."""
import pandas as pd

from analysis.research_e import evaluate_episode


def test_episode_evaluates_all_targets_without_changing_the_forecast():
    frame = pd.DataFrame({
        "high": [101, 106, 111], "low": [99, 99, 99], "close": [100, 105, 110],
    })
    episode = {
        "kind": "developing_forecast", "formed_idx": 0, "direction": "UP",
        "points": [{"idx": 0}], "primary_target": {"kind": "level", "price": 105},
        "clusters": [{"kind": "cluster", "low": 110, "high": 112},
                     {"kind": "cluster", "low": 99, "high": 101}],
        "invalidation_price": 90, "current_wave": "3", "pattern": "impulse",
    }
    evaluated = evaluate_episode(frame, episode)
    assert (evaluated["outcome"], evaluated["event_idx"]) == ("target_first", 1)
    assert [(item["outcome"], item["event_idx"]) for item in evaluated["cluster_outcomes"]] == [
        ("target_first", 2), ("already_reached", None),
    ]
    assert "outcome" not in episode

    for kind in ("unlabeled", "completed_structure"):
        assert evaluate_episode(frame, {"kind": kind}) == {
            "kind": kind, "outcome": kind, "bars_to_event": None,
        }
