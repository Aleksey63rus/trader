"""Параллельная проверка реального короткого расчёта без доступа к базам."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pandas as pd

from analysis import analysis_cache_v2, jobs
from web.routers import charts


def test_parallel_same_and_distinct_slices_keep_their_results(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_cache_v2, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(analysis_cache_v2, "cache_enabled", lambda: True)
    monkeypatch.setattr(jobs, "_JOBS", {})
    monkeypatch.setattr(jobs, "_RUNNING", {})
    monkeypatch.setattr(charts, "_ANALYSIS_TIMING", {})
    monkeypatch.setattr(charts, "_higher_timeframe", lambda *_args: None)
    monkeypatch.setattr(charts, "series_times", lambda *_args, **_kwargs: {})
    values = 100 + np.sin(np.arange(120) / 3) * 5
    history = pd.DataFrame({"open": values, "high": values + 1, "low": values - 1,
                            "close": values, "volume": 100.},
                           index=pd.date_range("2026-01-01", periods=len(values), freq="D"))
    changed = history.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] += .1
    gate = Barrier(6)

    def request(number):
        data = history if number < 4 else changed
        gate.wait(timeout=10)
        result, higher = charts.analyze_history("SBER", data, "D")
        key = charts._analysis_key("SBER", "D", data, higher=higher)
        return key, [item.to_dict() for item in result]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(request, range(6)))
    assert len({item[0] for item in results[:4]}) == 1
    assert len({item[0] for item in results[4:]}) == 1
    assert results[0][0] != results[4][0]
    assert all(item[1] == results[0][1] for item in results[:4])
    assert results[4][1] == results[5][1]
    assert len(list(tmp_path.glob("*.json"))) == 2
    for key, _ in (results[0], results[4]):
        assert analysis_cache_v2.load_cached_analysis(key) is not None
    first_time = charts._ANALYSIS_TIMING[results[0][0]]["_calculated_at"]
    charts.analyze_history("SBER", history, "D")
    timing = charts._analysis_timing("SBER", "D", history, None)
    assert timing["from_cache"] is True
    assert timing["calculated_at"] == first_time
