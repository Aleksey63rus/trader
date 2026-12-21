"""Воспроизведение коллизии недельного кэша без изменения рыночных данных."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.count_engine import _htf_key, _htf_primary, clear_htf_cache


def signature(count):
    if count is None:
        return None
    return count.pattern, count.direction, count.current_wave, [(p["idx"], p["price"]) for p in count.points]


def main():
    index = pd.date_range("2022-01-07", periods=72, freq="7D")
    number = np.arange(len(index))
    close = 100 + np.sin(number / 3) * 8 + number * 0.1
    original = pd.DataFrame({"open": close, "high": close + 2, "low": close - 2,
                             "close": close, "volume": 100.}, index=index)
    corrected = original.copy()
    corrected.loc[index[10], "low"] -= 25
    clear_htf_cache()
    _htf_primary(original, "CHECK", use_cache=True)
    cached = _htf_primary(corrected, "CHECK", use_cache=True)
    actual = _htf_primary(corrected, "CHECK", use_cache=False)
    same_key = _htf_key(original, "CHECK") == _htf_key(corrected, "CHECK")
    print("Одинаковый ключ при изменении минимума:", same_key)
    print("Точки из кэша:", signature(cached))
    print("Точки после пересчёта:", signature(actual))
    print("Результаты различаются:", signature(cached) != signature(actual))


if __name__ == "__main__":
    main()
