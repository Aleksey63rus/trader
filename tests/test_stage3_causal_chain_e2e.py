import numpy as np
import pandas as pd
import pytest
from analysis.causal_chain import analyze_asof


def test_main_and_chain_ignore_future_and_keep_weekends():
    index = pd.date_range("2026-09-01", periods=110, freq="D")
    close = 100 + np.sin(np.arange(110) / 4) * 5
    frame = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                          "close": close, "volume": 10.}, index=index)
    cutoff = index[89]
    assert any(index[:90].day_of_week >= 5)
    altered = frame.copy()
    altered.loc[index[90]:, "high"] += 1000
    kwargs = dict(available_through=cutoff, symbol="SBER", timeframe="D", degree="intermediate")
    first = analyze_asof(frame, **kwargs)
    second = analyze_asof(altered, **kwargs)
    assert first[0] and first[0][0].status != "unlabeled"
    assert [[x.to_dict() for x in group] for group in first] == [[x.to_dict() for x in group] for group in second]
    with pytest.raises(ValueError):
        analyze_asof(frame, extra_limit=2, **kwargs)
