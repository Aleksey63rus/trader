import pandas as pd

from analysis import wave_chain


def test_previous_search_uses_all_supplied_bars_and_requires_caller_cutoff(monkeypatch):
    index = pd.date_range("2026-12-01", periods=10, freq="D")
    frame = pd.DataFrame({"open": 10., "high": 11., "low": 9., "close": 10., "volume": 1.}, index=index)
    lengths = []
    monkeypatch.setattr(wave_chain, "calc_atr", lambda df, _period: pd.Series([1.] * len(df)))
    monkeypatch.setattr(wave_chain, "find_swings", lambda df, **kw: lengths.append(len(df)) or [])
    monkeypatch.setattr(wave_chain, "search_impulses", lambda *a, **kw: [])
    monkeypatch.setattr(wave_chain, "search_corrections", lambda *a, **kw: [])
    monkeypatch.setattr(wave_chain, "search_diagonals", lambda *a, **kw: [])
    assert wave_chain._search_before(frame.iloc[:5], 2, symbol="SBER", timeframe="D", degree="intermediate") == []
    assert lengths == [5, 5]
    lengths.clear()
    assert wave_chain._search_before(frame, 2, symbol="SBER", timeframe="D", degree="intermediate") == []
    assert lengths == [10, 10]
