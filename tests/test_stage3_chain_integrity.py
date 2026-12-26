from analysis.models import WaveCount
from analysis.wave_chain import prior_chain


def _wave(indexes, *, status="complete", end_price=10.0, end_kind="LOW", score=0.5):
    points = [{"idx": idx, "price": 10.0, "kind": "LOW", "timestamp": f"2026-12-{idx+1:02}"} for idx in indexes]
    points[-1]["price"] = end_price
    points[-1]["kind"] = end_kind
    return WaveCount("SBER", "D", "intermediate", "zigzag", status, "DOWN", points=points,
                     score=score, current_wave="C", current_wave_status="complete")


def test_chain_rejects_mismatched_junction_and_invalid_status():
    current = _wave([6, 7, 8, 9], status="developing")
    wrong_price = _wave([0, 1, 2, 6], end_price=11.0, score=0.9)
    wrong_kind = _wave([1, 2, 3, 6], end_kind="HIGH", score=0.9)
    invalid = _wave([2, 3, 4, 6], status="invalid", score=1.0)
    good = _wave([0, 2, 4, 6], score=0.1)
    # Изолируем проверку стыка: этим тестом не оцениваются правила зигзага.
    from unittest.mock import patch
    with patch("analysis.te_checklist.evaluate_checklist", return_value={"verdict": "open"}):
        assert prior_chain(current, [wrong_price, wrong_kind, invalid, good]) == [good]


def test_chain_never_runs_extra_search_by_default(monkeypatch):
    import analysis.wave_chain as chain
    current = _wave([6, 7, 8, 9], status="developing")
    monkeypatch.setattr(chain, "_search_before", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected search")))
    assert chain.prior_chain(current, [], history=object()) == []
