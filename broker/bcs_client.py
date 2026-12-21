"""Клиент БКС Trade API только для чтения свечей и справочника.

Документация: https://trade-api.bcs.ru/
Боевые заявки выключены. Токен читается из окружения и в журнал не пишется.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Awaitable

import pandas as pd
import requests

from broker.base import AbstractBrokerClient
from core.tls import explain_tls, verified_session

log = logging.getLogger("investor.broker")

TOKEN_URL = "https://be.broker.ru/trade-api-keycloak/realms/tradeapi/protocol/openid-connect/token"
CANDLES_URL = "https://be.broker.ru/trade-api-market-data-connector/api/v1/candles-chart"
INSTRUMENTS_URL = "https://be.broker.ru/trade-api-information-service/api/v1/instruments/by-tickers"
LIVE_ORDERS = False
INTERVALS = {"1H": "H1", "H1": "H1", "H4": "H4", "4H": "H4", "D": "D", "1M": "M1", "M1": "M1", "W": "W"}


class BcsBrokerClient(AbstractBrokerClient):
    """Чтение рынка БКС. Заявки не отправляются."""

    def __init__(
        self,
        refresh_token: str | None = None,
        *,
        session: requests.Session | None = None,
        transport: Callable[..., Any] | None = None,
        timeout: float = 20.0,
    ) -> None:
        self._refresh_token = refresh_token if refresh_token is not None else os.getenv("BCS_REFRESH_TOKEN")
        self._session = session
        self._transport = transport
        self._timeout = timeout
        self._access_token = None
        self._access_expires_at = 0.0

    def _http(self):
        if self._session is None:
            self._session = verified_session("Investor/bcs-readonly")
        return self._session

    def _request(self, method: str, url: str, **kwargs):
        if self._transport is not None:
            return self._transport(method, url, **kwargs)
        delay = 1.0
        last = None
        for attempt in range(3):
            try:
                response = self._http().request(method, url, timeout=self._timeout, **kwargs)
                if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(delay)
                    delay *= 2
                    continue
                return response
            except requests.RequestException as exc:
                last = exc
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(explain_tls(last) if last else "БКС сейчас недоступен") from last

    def _token(self) -> str:
        if not self._refresh_token:
            raise RuntimeError("Токен БКС не задан. Аналитика работает на локальной истории.")
        if self._access_token and time.time() < self._access_expires_at - 30:
            return self._access_token
        response = self._request(
            "POST",
            TOKEN_URL,
            data={
                "client_id": "trade-api-read",
                "grant_type": "refresh_token",
                "refresh_token": self._refresh_token,
            },
        )
        if getattr(response, "status_code", 500) != 200:
            raise RuntimeError("БКС не выдал токен чтения. Проверьте локальную настройку, значение токена в ответ не выводится.")
        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise RuntimeError("БКС вернул ответ без токена чтения.")
        self._access_token = token
        self._access_expires_at = time.time() + float(payload.get("expires_in") or 0)
        return token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token()}"}

    async def get_candles(self, symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
        if interval not in INTERVALS:
            raise RuntimeError("Этот интервал в документации БКС не указан. Локальная история остаётся доступной.")
        timeframe = INTERVALS[interval]
        response = self._request(
            "GET",
            CANDLES_URL,
            headers=self._headers(),
            params={
                "classCode": "TQBR",
                "ticker": symbol.upper(),
                "timeFrame": timeframe,
                "startDate": start,
                "endDate": end,
            },
        )
        if response.status_code != 200:
            raise RuntimeError("БКС не вернул свечи.")
        bars = response.json().get("bars") or response.json().get("candles") or []
        if not bars:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        frame = pd.DataFrame(bars)
        stamp = "dateTime" if "dateTime" in frame.columns else "datetime"
        frame[stamp] = pd.to_datetime(frame[stamp])
        frame = frame.rename(columns={stamp: "datetime"}).set_index("datetime").sort_index()
        return frame[["open", "high", "low", "close", "volume"]].astype(float)

    async def get_portfolio(self) -> dict[str, Any]:
        raise RuntimeError("Чтение портфеля в этом поручении не выполняется.")

    async def get_instrument_info(self, symbol: str) -> dict[str, Any]:
        response = self._request(
            "POST",
            INSTRUMENTS_URL,
            headers=self._headers(),
            json={"tickers": [symbol.upper()], "page": 1, "size": 20},
        )
        if response.status_code != 200:
            raise RuntimeError("БКС не вернул справочник инструмента.")
        payload = response.json()
        rows = payload if isinstance(payload, list) else payload.get("instruments") or payload.get("data") or []
        if not rows:
            raise RuntimeError(f"В справочнике БКС нет инструмента {symbol.upper()}.")
        item = rows[0]
        return {
            "symbol": symbol.upper(),
            "lot_size": item.get("lotSize") or item.get("lot_size"),
            "min_price_step": item.get("minPriceStep") or item.get("min_price_step"),
            "name": item.get("name") or item.get("shortName"),
            "class_code": item.get("classCode") or "TQBR",
        }

    async def place_order(self, symbol: str, side: str, quantity: int, order_type: str, price: float | None = None) -> str:
        raise RuntimeError("Реальные заявки выключены. Используется только локальный paper-режим.")

    async def cancel_order(self, order_id: str) -> bool:
        raise RuntimeError("Реальные заявки выключены.")

    async def subscribe_candles(self, symbol: str, interval: str, callback: Callable[[dict[str, Any]], Awaitable[None] | None]) -> None:
        raise RuntimeError("Поток БКС в этом поручении не подключается.")

    async def subscribe_ticks(self, symbol: str, callback: Callable[[dict[str, Any]], Awaitable[None] | None]) -> None:
        raise RuntimeError("Поток БКС в этом поручении не подключается.")
