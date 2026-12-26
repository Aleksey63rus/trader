import pandas as pd
import pytest
from analysis import wave_chain
from analysis.models import WaveCount
from analysis.swing_detector import SwingPoint, find_swings


def _frame():
    # Суббота 05.12 и воскресенье 06.12 остаются в ряду.
    index = pd.date_range("2026-12-04", periods=10, freq="D")
    return pd.DataFrame({"open": 10., "high": 11., "low": 9., "close": 10., "volume": 1.}, index=index)


def test_real_extremum_appears_only_after_right_hand_candles():
    index = pd.date_range("2026-12-04", periods=7, freq="D")
    highs = [10., 11., 15., 12., 11., 10., 9.]
    frame = pd.DataFrame({"high": highs, "low": [x - 1 for x in highs], "close": [x - 0.5 for x in highs]}, index=index)
    early = find_swings(frame.iloc[:4], lookback=2, atr_period=2, atr_multiplier=0)
    confirmed = find_swings(frame.iloc[:5], lookback=2, atr_period=2, atr_multiplier=0)
    assert not any(p.idx == 2 and p.kind == "HIGH" for p in early)
    assert any(p.idx == 2 and p.kind == "HIGH" and p.confirmed_idx == 4 for p in confirmed)


def test_search_cuts_future_and_delays_confirmation(monkeypatch):
    frame = _frame()
    inspected = []
    point = SwingPoint(idx=2, timestamp=frame.index[2], price=11., kind="HIGH", confirmed_idx=5)
    monkeypatch.setattr(wave_chain, "calc_atr", lambda df, _period: pd.Series([1.] * len(df)))
    monkeypatch.setattr(wave_chain, "find_swings", lambda df, **kw: [point])
    monkeypatch.setattr(wave_chain, "search_impulses", lambda coarse, df, **kw: inspected.append((len(df), list(coarse), list(kw["fine_swings"]))) or [])
    monkeypatch.setattr(wave_chain, "search_corrections", lambda *a, **kw: [])
    monkeypatch.setattr(wave_chain, "search_diagonals", lambda *a, **kw: [])
    def run(source, date):
        return wave_chain._search_before(source, 2, symbol="SBER", timeframe="D", degree="intermediate", available_through=date)
    run(frame, frame.index[4])
    assert inspected[-1] == (5, [], [])
    run(frame, frame.index[5])
    assert inspected[-1] == (6, [point], [point])
    changed = frame.copy()
    changed.iloc[6:, changed.columns.get_loc("high")] = 999.
    run(changed, frame.index[5])
    assert inspected[-1] == (6, [point], [point])
    with pytest.raises(ValueError):
        run(frame, pd.Timestamp("2026-12-04 12:00"))


def test_extra_search_requires_confirmed_main_and_empty_pool(monkeypatch):
    frame = _frame()
    point = {"idx": 2, "timestamp": str(frame.index[2]), "price": 11., "kind": "HIGH", "confirmed_idx": 5}
    count = WaveCount("SBER", "D", "intermediate", "impulse", "developing", "DOWN", points=[point])
    with pytest.raises(ValueError, match="подтверждения"):
        wave_chain.prior_chain(count, [], history=frame, extra_limit=1, available_through=frame.index[4])
    with pytest.raises(ValueError, match="пустой пул"):
        wave_chain.prior_chain(count, [count], history=frame, extra_limit=1, available_through=frame.index[5])
    with pytest.raises(ValueError, match="дата"):
        wave_chain.prior_chain(count, [], history=frame, extra_limit=1)
    calls = []
    monkeypatch.setattr(wave_chain, "_search_before", lambda history, end, **kw: calls.append(kw["available_through"]) or [])
    cache = {}
    for date in (frame.index[5], frame.index[5], frame.index[6]):
        wave_chain.prior_chain(count, [], history=frame, extra_limit=1, available_through=date, search_cache=cache)
    changed = frame.copy()
    changed.loc[frame.index[0], "close"] = 10.5
    wave_chain.prior_chain(count, [], history=changed, extra_limit=1, available_through=frame.index[5], search_cache=cache)
    assert calls == [frame.index[5], frame.index[6], frame.index[5]]
