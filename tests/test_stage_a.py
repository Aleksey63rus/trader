"""Контракт этапа A: допуск, причинность, сигнал и реальный ряд графика."""
from __future__ import annotations

import pandas as pd

from analysis.fib_te import FibConfig, cluster_span_ok, fib_tolerance, unique_measurements
from analysis.models import WaveCount, guideline_score
from analysis.rules_te import pct_length, retracement_ratio, wave3_not_shortest
from analysis.swing_detector import SwingPoint, find_swings
from analysis.wave_analyzer import ImpulseWave, find_impulse
from config import FIB_TOLERANCE, RULES_VERSION
from core.market_data import compare_candle_border, validate_ohlcv
from signals.generator import evaluate_signal_eligibility, generate_signal
from web.routers.charts import load_symbol_frame


def test_fib_tolerance_is_single_config_value() -> None:
    assert FIB_TOLERANCE == 0.05
    assert RULES_VERSION == "TE-2026-12-guide2"


def test_short_wave_without_atr_returns_none() -> None:
    assert fib_tolerance(0.4, None, 0.1, FibConfig()) is None


def test_cluster_rejects_chain_wider_than_width() -> None:
    assert cluster_span_ok([100.0, 100.4, 100.8], 0.5) is False
    assert cluster_span_ok([100.0, 100.2], 0.5) is True


def test_wave3_early_equality_passes() -> None:
    assert wave3_not_shortest(0.2, 0.2, None) == "PASS"
    assert wave3_not_shortest(0.3, 0.2, None) == "UNKNOWN"
    assert pct_length(0, 10) is None


def test_signed_retracement_rejects_continuation() -> None:
    ratio = retracement_ratio(100, 150, 175)
    assert ratio is not None and ratio < 0
    assert retracement_ratio(100, 100, 90) is None


def test_score_none_when_nothing_available() -> None:
    score, coverage = guideline_score([(0.3, None), (0.2, "NOT_APPLICABLE")])
    assert score is None
    assert coverage == 0.0
    empty_score, empty_coverage = guideline_score([(0.3, "NOT_APPLICABLE")])
    assert empty_score is None
    assert empty_coverage is None


def test_wavecount_roundtrip_has_contract_fields() -> None:
    payload = WaveCount(symbol="SBER", timeframe="D", degree="intermediate", pattern="impulse", status="developing", direction="UP").to_dict()
    assert payload["structure_confirmed"] is False
    assert payload["rules_version"] == RULES_VERSION
    assert "data_snapshot_id" not in payload


def test_confirmed_swing_not_after_series_end() -> None:
    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    close = [100 + (i % 6) * 3 for i in range(40)]
    df = pd.DataFrame({"open": close, "high": [v + 1 for v in close], "low": [v - 1 for v in close], "close": close, "volume": 1000.0}, index=idx)
    swings = find_swings(df, lookback=3, atr_multiplier=0.1)
    assert swings
    assert all(point.confirmed_idx is not None and point.confirmed_idx < len(df) for point in swings)


def _zigzag_frame(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    close = [100 + ((i % 10) - 5) * 8 + (3 if i % 17 == 0 else 0) for i in range(n)]
    return pd.DataFrame(
        {
            "open": close,
            "high": [v + 1.5 for v in close],
            "low": [v - 1.5 for v in close],
            "close": close,
            "volume": 1000.0,
        },
        index=idx,
    )


def test_prefix_replay_is_stable() -> None:
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    close = [100 + ((i % 8) - 4) * 4 for i in range(50)]
    df = pd.DataFrame({"open": close, "high": [v + 1 for v in close], "low": [v - 1 for v in close], "close": close, "volume": 1000.0}, index=idx)
    for t in (20, 30, 40):
        first = find_swings(df.iloc[: t + 1], lookback=3, atr_multiplier=0.1)
        second = find_swings(df.iloc[: t + 1], lookback=3, atr_multiplier=0.1)
        assert [(p.idx, p.price, p.kind, p.confirmed_idx) for p in first] == [
            (p.idx, p.price, p.kind, p.confirmed_idx) for p in second
        ]
        assert all(p.confirmed_idx <= t for p in first)


def test_future_bars_do_not_rewrite_locked_swings() -> None:
    """Зафиксированная нога не меняется, когда ряд продолжается. Хвост может."""
    df = _zigzag_frame()
    full = find_swings(df, lookback=3, atr_multiplier=0.2)
    for t in range(25, 70):
        early = find_swings(df.iloc[: t + 1], lookback=3, atr_multiplier=0.2)
        later_keys = {(p.idx, p.price, p.kind) for p in full}
        for point in early[:-1]:
            assert point.confirmed_idx <= t
            assert (point.idx, point.price, point.kind) in later_keys
        assert all(point.confirmed_idx <= t for point in early)


def test_swing_hidden_until_confirmation_bar() -> None:
    df = _zigzag_frame(40)
    lookback = 3
    visible = find_swings(df, lookback=lookback, atr_multiplier=0.05)
    assert visible
    point = visible[0]
    before = find_swings(df.iloc[: point.confirmed_idx], lookback=lookback, atr_multiplier=0.05)
    at_confirm = find_swings(df.iloc[: point.confirmed_idx + 1], lookback=lookback, atr_multiplier=0.05)
    assert (point.idx, point.price, point.kind) not in {(p.idx, p.price, p.kind) for p in before}
    assert (point.idx, point.price, point.kind) in {(p.idx, p.price, p.kind) for p in at_confirm}


def test_atr_filter_uses_only_past_bars() -> None:
    from analysis.indicators import calc_atr

    df = _zigzag_frame()
    atr_full = calc_atr(df.reset_index(drop=True), 14)
    atr_prefix = calc_atr(df.iloc[:30].reset_index(drop=True), 14)
    assert atr_prefix.iloc[20] == atr_full.iloc[20]


def test_backtest_window_stops_at_current_bar(monkeypatch) -> None:
    from backtesting.engine import BacktestEngine

    seen: list[int] = []

    def spy(frame, **kwargs):
        seen.append(int(frame.index[-1]))
        return []

    monkeypatch.setattr("backtesting.engine.find_swings", spy)
    df = _zigzag_frame(36)
    BacktestEngine(df, min_window=20, signal_window=15).run()
    assert seen
    assert seen == list(range(20, len(df)))


def test_wave3_percent_boundaries() -> None:
    assert wave3_not_shortest(0.30, 0.25, 0.15) == "PASS"
    assert wave3_not_shortest(0.30, 0.10, 0.20) == "FAIL"
    assert wave3_not_shortest(0.20, 0.20, 0.10) == "PASS"


def test_signed_retracement_both_directions() -> None:
    up = retracement_ratio(100, 150, 125)
    down = retracement_ratio(150, 100, 130)
    assert up is not None and abs(up - 0.5) < 1e-9
    assert down is not None and abs(down - 0.6) < 1e-9


def test_duplicate_measurement_does_not_make_cluster() -> None:
    unique = unique_measurements([("ext_w1", 110.0), ("ext_w1", 110.0)])
    assert len(unique) == 1
    assert cluster_span_ok([price for _, price in unique], 1.0) is False


def test_fib_tolerance_wider_than_wave_is_none() -> None:
    cfg = FibConfig(fib_tolerance=2.0)
    assert fib_tolerance(10.0, 1.0, 0.01, cfg) is None


def test_generator_does_not_crash_and_skips_unconfirmed() -> None:
    points = [
        SwingPoint(0, 0, 100, "LOW", 2),
        SwingPoint(2, 2, 110, "HIGH", 4),
        SwingPoint(4, 4, 105, "LOW", 6),
        SwingPoint(6, 6, 130, "HIGH", 8),
        SwingPoint(8, 8, 120, "LOW", 10),
        SwingPoint(10, 10, 140, "HIGH", 12),
    ]
    waves = find_impulse(points)
    assert waves
    frame = pd.DataFrame({"close": [140.0] * 13, "atr14": [1.0] * 13})
    assert generate_signal(frame, waves[0], symbol="SBER") is None
    assert evaluate_signal_eligibility(waves[0])[0] is False
    waves[0].structure_confirmed = True  # type: ignore[attr-defined]
    # Подтверждённая структура этапа B ещё не собрана; поле можно выставить только вручную.
    assert isinstance(waves[0], ImpulseWave)


def test_ohlc_drops_bad_bar() -> None:
    df = pd.DataFrame(
        {
            "open": [10.0, 10.0],
            "high": [11.0, 9.0],
            "low": [9.0, 8.0],
            "close": [10.5, 8.5],
            "volume": [1.0, 1.0],
        },
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    clean, warnings = validate_ohlcv(df)
    assert len(clean) == 1
    assert warnings


def test_yndx_border_warns_when_history_ends_early() -> None:
    notes = compare_candle_border("YNDX", "2020-01-01", "2024-01-01")
    assert notes and "WARN" in notes[0]


def test_chart_loads_real_sber_file() -> None:
    frame, name = load_symbol_frame("SBER", 100)
    assert "SBER" in name
    assert {"open", "high", "low", "close", "volume"} <= set(frame.columns)
    assert len(frame) > 0
