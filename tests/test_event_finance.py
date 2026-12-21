"""Причинная проверка сценариев без искусственного срока и одного paper-счёта."""
from __future__ import annotations

import pandas as pd
import pytest
import sqlite3
import math

from analysis.data_fingerprint import data_slice_id
import analysis.event_research as event_research
from analysis.finance_backtest import buy_and_hold, simulate_scenario
from analysis.models import WaveCount
from analysis.paper import PaperBroker
from analysis.research_e import freeze_hypothesis
from config import RULES_VERSION
import research.run_finance_backtest as runner
import research.run_event_research as event_runner
from analysis.scenario_timeline import Issue
from research.audit_event_outcomes import describe_nonoverlapping


def frame_of(n=35):
    return pd.DataFrame({"open": [100.] * n, "high": [101.] * n, "low": [99.] * n,
                         "close": [100.] * n, "volume": [1.] * n},
                        index=pd.date_range("2024-01-01", periods=n))


def issue(**overrides):
    result = {"episode_id": "one", "formed_idx": 0, "direction": "UP",
              "target": 110., "cancel": 90., "boundary": "strict"}
    return {**result, **overrides}


def test_no_event_keeps_position_open_even_after_twenty_bars():
    broker = PaperBroker()
    result = simulate_scenario(frame_of(), issue(), broker=broker)
    assert result["status"] == "pending"
    assert "pnl" not in result
    assert broker.state.position == 1
    assert len(result["trades"]) == 1


def test_target_after_old_window_closes_on_next_open():
    frame = frame_of()
    frame.iloc[25, frame.columns.get_loc("high")] = 111.
    frame.iloc[26, frame.columns.get_loc("open")] = 102.
    frame.iloc[26, frame.columns.get_loc("high")] = 103.
    result = simulate_scenario(frame, issue())
    assert result["status"] == "target_first"
    assert (result["event_idx"], result["exit_idx"]) == (25, 26)
    assert result["trades"][-1]["price"] == pytest.approx(102 * (1 - 0.0002))


def test_first_open_past_level_does_not_create_an_instant_trade():
    frame = frame_of(4)
    frame.iloc[1, frame.columns.get_loc("open")] = 111.
    result = simulate_scenario(frame, issue())
    assert result["status"] == "missed_at_open"
    assert result["trades"] == []


def test_ambiguous_bar_exits_after_close_without_claiming_which_was_first():
    frame = frame_of(4)
    frame.iloc[1, frame.columns.get_loc("high")] = 111.
    frame.iloc[1, frame.columns.get_loc("low")] = 89.
    result = simulate_scenario(frame, issue())
    assert result["status"] == "ambiguous"
    assert result["exit_idx"] == 2
    assert len(result["trades"]) == 2


def test_buy_and_hold_uses_same_exit_open():
    frame = frame_of(4)
    frame.iloc[2, frame.columns.get_loc("open")] = 101.
    frame.iloc[2, frame.columns.get_loc("close")] = 150.
    assert buy_and_hold(frame, 1, 2)["trades"][-1]["price"] == pytest.approx(101 * (1 - 0.0002))


def _research_fixture(tmp_path, monkeypatch):
    frame = frame_of(8)
    frame.iloc[4, frame.columns.get_loc("high")] = 111.
    frame.iloc[5, frame.columns.get_loc("open")] = 104.
    frame.iloc[5, frame.columns.get_loc("high")] = 105.
    rows = []
    for index, target in ((0, 110.), (2, 115.)):
        count = WaveCount(symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
                          status="developing", direction="UP", role="primary", current_wave="3",
                          current_wave_status="developing", invalidation_price=90.,
                          points=[{"idx": 0, "confirmed_idx": 0, "timestamp": str(frame.index[0]),
                                   "price": 100., "kind": "LOW"}],
                          targets=[{"kind": "level", "id": "target", "price": target}])
        row = freeze_hypothesis(count, formed_at=str(frame.index[index]), formed_idx=index, close=100.)
        snapshot = f"TEST:D:{data_slice_id(frame)[:16]}:{RULES_VERSION}"
        row.update(data_snapshot_id=snapshot, experiment="E5", horizon_bars=None, observations=1,
                   last_seen=str(frame.index[index]))
        rows.append(row)
    monkeypatch.setattr(event_research, "EVENT_ROOT", tmp_path)
    monkeypatch.setattr(event_research, "code_fingerprint", lambda: "fixture")
    monkeypatch.setattr(event_research, "WARMUP_BARS", 0)
    for start, length in ((1, 1), (3, 5)):
        rows.append({"kind": "unlabeled", "symbol": "TEST", "role": "primary", "formed_idx": start,
                     "formed_at": str(frame.index[start]), "observations": length,
                     "last_seen": str(frame.index[start + length - 1])})
    event_research.publish_research("TEST", frame, rows, code_sha256="fixture")
    monkeypatch.setattr(runner, "load_sqlite_daily", lambda _symbol: frame)
    monkeypatch.setattr(runner, "market_db_path", lambda _symbol: tmp_path / "TEST.sqlite")
    monkeypatch.setattr(runner, "snapshot_record", lambda *_args: {"ohlcv_sha256": data_slice_id(frame)})
    return frame


def test_finance_uses_one_position_and_skips_overlapping_signal(tmp_path, monkeypatch):
    _research_fixture(tmp_path, monkeypatch)
    result = runner.run_symbol("TEST")
    assert result["status"] == "ok"
    assert result["resolved"] == 1
    assert result["skipped_overlap"] == 1
    assert (result["raw_trades"][0]["entry_idx"], result["raw_trades"][0]["exit_idx"]) == (1, 5)


def test_finance_refuses_unverified_daily_history(tmp_path, monkeypatch):
    frame = _research_fixture(tmp_path, monkeypatch)
    frame.iloc[0, frame.columns.get_loc("close")] = 100.5
    result = runner.run_symbol("TEST")
    assert result["status"] == "unverified_snapshot"
    assert "pnl" not in result


def test_finance_does_not_treat_index_or_future_as_stock():
    assert runner.run_symbol("IMOEX2")["status"] == "not_supported"
    assert runner.run_symbol("IMOEXF")["status"] == "not_supported"


def test_new_research_captures_one_frame_and_freezes_the_version(tmp_path, monkeypatch):
    frame = frame_of(8)
    count = WaveCount(symbol="TEST", timeframe="D", degree="intermediate", pattern="impulse",
                      status="developing", direction="UP", role="primary", current_wave="3",
                      current_wave_status="developing", invalidation_price=90.,
                      points=[{"idx": 0, "confirmed_idx": 0, "timestamp": str(frame.index[0]),
                               "price": 100., "kind": "LOW"}],
                      targets=[{"kind": "level", "id": "target", "price": 110.}])
    monkeypatch.setattr(event_research, "EVENT_ROOT", tmp_path)
    monkeypatch.setattr(event_research, "code_fingerprint", lambda: "fixture")
    monkeypatch.setattr(event_research, "WARMUP_BARS", 2)
    monkeypatch.setattr(event_runner, "code_fingerprint", lambda: "fixture")
    monkeypatch.setattr(event_runner, "WARMUP_BARS", 2)
    monkeypatch.setattr(event_runner, "market_db_path", lambda _symbol: tmp_path / "TEST.sqlite")
    monkeypatch.setattr(event_runner, "read_timeframe", lambda *_args: frame)
    monkeypatch.setattr(event_runner, "analyze_prefix", lambda _frame, idx, *_args, **_kw: idx)
    monkeypatch.setattr(event_runner, "hypotheses_for_mode", lambda _prepared, _rank: [count])
    directory = event_runner.run_symbol("TEST", workers=1)
    assert (directory / "snapshot.json").exists()
    meta, rows = event_research.verified_research("TEST", frame)
    assert meta["policy"] == "level-until-event-v1"
    assert len(rows) == 1 and rows[0]["observations"] == 6
    assert rows[0]["horizon_bars"] is None
    monkeypatch.setattr(event_research, "code_fingerprint", lambda: "changed-code")
    assert event_research.verified_research("TEST", frame) is None


def test_partial_research_cannot_be_published_as_complete(tmp_path, monkeypatch):
    frame = frame_of(8)
    monkeypatch.setattr(event_research, "EVENT_ROOT", tmp_path)
    monkeypatch.setattr(event_research, "WARMUP_BARS", 0)
    monkeypatch.setattr(event_research, "code_fingerprint", lambda: "fixture")
    one_day = {"kind": "unlabeled", "formed_idx": 0, "formed_at": str(frame.index[0]),
               "observations": 1, "last_seen": str(frame.index[0])}
    with pytest.raises(ValueError, match="не покрывает"):
        event_research.publish_research("TEST", frame, [one_day], code_sha256="fixture")


def test_unfinished_and_ambiguous_events_are_not_counted_as_successes():
    def item(index, outcome, event):
        return Issue(str(index), index, 110., outcome, event, None, "primary", "strict", 90.)
    result = describe_nonoverlapping([
        item(0, "target_first", 10), item(3, "target_first", 8),
        item(11, "invalidated", 14), item(15, "ambiguous", 17), item(18, "pending", None),
    ])
    assert result["n"] == 4
    assert (result["target_first"], result["invalidated"], result["ambiguous"], result["pending"]) == (1, 1, 1, 1)
    assert result["observed_bounds"] == [0.25, 0.75]
    assert result["skipped_overlaps"] == 1
    assert result["published_validated"] is False


def test_real_engine_multiprocessing_uses_one_saved_sqlite_slice(tmp_path, monkeypatch):
    path = tmp_path / "TEST.sqlite"
    dates = pd.date_range("2024-01-01", periods=84)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE candles (ts TEXT, timeframe TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, value REAL, source TEXT)")
        bars = []
        for i, stamp in enumerate(dates):
            close = 100 + math.sin(i / 4) * 3
            bars.append((str(stamp), "D", close, close + 1, close - 1, close, 100., None, "fixture"))
        conn.executemany("INSERT INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", bars)
    monkeypatch.setattr(event_research, "EVENT_ROOT", tmp_path / "output")
    monkeypatch.setattr(event_runner, "market_db_path", lambda _symbol: path)
    output = event_runner.run_symbol("TEST", workers=2)
    saved = event_research.decode_frame((output / "snapshot.json").read_bytes())
    meta, rows = event_research.verified_research("TEST", saved)
    assert meta["bars"] == 84
    assert meta["snapshot_method"] == "single-frame-ohlcv-v1"
    assert rows and all(row.get("horizon_bars") is None for row in rows if row.get("kind") != "unlabeled")
