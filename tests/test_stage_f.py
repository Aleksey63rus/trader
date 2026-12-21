"""Этап F: имитация БКС, paper-режим, уведомления и финансовая неоднозначность."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pandas as pd

from analysis.finance_backtest import simulate_scenario
from analysis.notify import LocalNotifier
from analysis.paper import PaperBroker
from broker.bcs_client import LIVE_ORDERS, BcsBrokerClient


def _frame():
    index = pd.date_range("2024-01-01", periods=6, freq="D")
    return pd.DataFrame({
        "open": [100, 101, 102, 103, 104, 105],
        "high": [101, 110, 103, 104, 105, 106],
        "low": [99, 100, 101, 102, 103, 104],
        "close": [100.5, 109, 102.5, 103.5, 104.5, 105.5],
        "volume": [1, 1, 1, 1, 1, 1],
    }, index=index)


def test_orders_stay_disabled():
    assert LIVE_ORDERS is False
    client = BcsBrokerClient(refresh_token="secret")
    try:
        asyncio.run(client.place_order("SBER", "buy", 1, "market"))
    except RuntimeError as exc:
        assert "выключены" in str(exc)
    else:
        raise AssertionError("заявка не должна исполниться")


def test_bcs_reads_mocked_candles_without_printing_token():
    seen = {}

    def transport(method, url, **kwargs):
        seen["method"] = method
        seen["url"] = url
        if "token" in url:
            assert kwargs["data"]["refresh_token"] == "secret"
            return SimpleNamespace(status_code=200, json=lambda: {"access_token": "access", "expires_in": 60})
        return SimpleNamespace(status_code=200, json=lambda: {"bars": [
            {"dateTime": "2024-01-02T00:00:00", "open": 1, "high": 2, "low": 1, "close": 2, "volume": 3},
        ]})

    client = BcsBrokerClient(refresh_token="secret", transport=transport)
    frame = asyncio.run(client.get_candles("SBER", "D", "2024-01-01", "2024-01-02"))
    assert len(frame) == 1
    assert seen["method"] == "GET"
    assert "secret" not in str(frame)


def test_paper_recovers_and_rejects_duplicate():
    broker = PaperBroker(cash=10_000)
    broker.apply("a", "buy", 1, 100, "вход")
    again = broker.apply("a", "buy", 1, 100, "вход")
    assert again["status"] == "duplicate"
    assert broker.state.position == 1


def test_exit_uses_next_open_after_closed_event():
    frame = _frame()
    result = simulate_scenario(frame, {
        "episode_id": "e2",
        "formed_idx": 0,
        "direction": "UP",
        "target": 110,
        "cancel": 90,
        "boundary": "strict",
    })
    assert result["status"] == "target_first"
    assert result["exit_idx"] == 2
    assert result["trades"][-1]["price"] < 102.5


def test_same_bar_target_and_cancel_is_ambiguous():
    frame = _frame()
    frame.loc[frame.index[1], ["high", "low"]] = [120, 80]
    result = simulate_scenario(frame, {
        "episode_id": "e1",
        "formed_idx": 0,
        "direction": "UP",
        "target": 110,
        "cancel": 90,
        "boundary": "strict",
    })
    assert result["status"] == "ambiguous"


def test_notifications_do_not_send_when_disabled():
    notifier = LocalNotifier(enabled=False)
    assert notifier.send("1", "SBER", "текст")["status"] == "disabled"
    notifier.enabled = True
    first = notifier.send("2", "SBER", "текст")
    second = notifier.send("2", "SBER", "текст")
    assert first["status"] == "stored"
    assert second["status"] == "duplicate"
    assert notifier.send("3", "SBER", " ")["status"] == "error"
