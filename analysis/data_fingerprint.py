"""Отпечаток дневных данных для сравнения срезов графика и анализа."""
import hashlib

import pandas as pd


def data_slice_id(frame: pd.DataFrame) -> str:
    """Включает даты и точные значения всех пяти полей OHLCV в исходном порядке."""
    fields = frame[["open", "high", "low", "close", "volume"]]
    digest = hashlib.sha256(b"investor-daily-ohlcv-v1\n")
    for stamp, *values in fields.itertuples(index=True, name=None):
        line = "|".join([pd.Timestamp(stamp).isoformat(), *(float(value).hex() for value in values)])
        digest.update((line + "\n").encode("ascii"))
    return digest.hexdigest()
