"""Изолированная выгрузка TQBR. Не пишет в рабочие базы графиков."""
from datetime import date
import json
from math import isfinite
import time

from requests import RequestException

from core.tls import verified_session
from market_data.snapshots import ROOT, digest, encode, now
from market_data.sources import HOST, rows

SYMBOLS = {
    "SBER": "RU0009029540", "GAZP": "RU0007661625", "LKOH": "RU0009024277",
    "ROSN": "RU000A0J2Q06", "NVTK": "RU000A0DKVS5", "MGNT": "RU000A0JKQU8",
    "NLMK": "RU0009046452",
}
HOME = ROOT / "data" / "research" / "m5_extension_20261228"
FROM, THROUGH = "2015-01-01", "2026-12-26"
BOARD = "engines/stock/markets/shares/boards/TQBR/securities/"
FIELDS = "BOARDID,SECID,TRADEDATE,TRADE_SESSION_DATE,TRADINGSESSION,OPEN,CLOSE,VALUE,NUMTRADES"
PRICES = ("open", "high", "low", "close", "volume", "value")


def valid(bar):
    return bool(bar and all(isinstance(bar.get(k), (int, float)) and isfinite(bar[k]) and bar[k] > 0
                            for k in PRICES)
                and bar["low"] <= min(bar["open"], bar["close"])
                and bar["high"] >= max(bar["open"], bar["close"]))


class Archive:
    def __init__(self, folder, offline=False):
        self.folder = folder
        self.offline = offline
        self.requests = []
        # Повтор расчётов читает только сохранённые страницы. Создание сеанса
        # даже без запроса пересобирает общий файл сертификатов на диске.
        self.client = None if offline else verified_session("Investor/M5-research")

    def get(self, route, **params):
        request = dict(route=route, params={"iss.meta": "off", **params})
        name = digest(request) + ".json"
        path = self.folder / name if self.folder else None
        if self.offline and path is None:
            raise FileNotFoundError("Не указан каталог сохранённых ответов ISS")
        if not self.offline and (path is None or not path.exists()):
            for delay in (0.12, 1, 3, 6):
                time.sleep(delay)
                try:
                    response = self.client.get(HOST + route, params=request["params"], timeout=22)
                    response.raise_for_status()
                    body = response.json()
                    break
                except (RequestException, ValueError):
                    if delay == 6:
                        raise
            data = dict(request=request, url=response.url, observed=now().isoformat(), body=body)
            if path is None:
                self.requests.append(dict(url=data["url"], at=data["observed"], proof=digest(body)))
                return body
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(encode(dict(data=data, proof=digest(data))))
        saved = json.loads(path.read_bytes())
        data = saved["data"]
        if data["request"] != request or saved["proof"] != digest(data):
            raise ValueError("Неверный запрос или отпечаток страницы ISS")
        self.requests.append(dict(file=path.name, proof=saved["proof"], url=data["url"], at=data["observed"]))
        return data["body"]


def security(get, symbol):
    entry, = rows(get(BOARD + symbol + ".json", **{"iss.only": "securities"}), "securities")
    if (entry["SECID"] != symbol or entry["BOARDID"] != "TQBR" or entry["ISIN"] != SYMBOLS[symbol]
            or entry["CURRENCYID"] not in ("SUR", "RUB") or min(entry["LOTSIZE"], entry["MINSTEP"]) <= 0):
        raise ValueError(f"Не подтверждён инструмент {symbol}")
    return {k: entry[k] for k in ("ISIN", "LOTSIZE", "MINSTEP", "STATUS", "CURRENCYID", "SHORTNAME")}


def history(get, symbol, code, start, end):
    result = {}
    total = None
    while True:
        reply = get("history/" + BOARD + symbol + ".json", tradingsession=code, start=len(result),
                    **{"from": start, "till": end, "history.columns": FIELDS})
        page, = rows(reply, "history.cursor")
        batch = rows(reply, "history")
        if page["INDEX"] != len(result) or total not in (None, page["TOTAL"]):
            raise ValueError("Изменилась выдача ISS")
        total = page["TOTAL"]
        for row in batch:
            day = row["TRADEDATE"]
            session = row["TRADE_SESSION_DATE"]
            if (row["BOARDID"] != "TQBR" or row["SECID"] != symbol or row["TRADINGSESSION"] != code
                    or not start <= day <= end or date.fromisoformat(day).isoformat() != day
                    or (session and date.fromisoformat(session) < date.fromisoformat(day))
                    or day in result):
                raise ValueError(f"Неоднозначная сессия {symbol} {day}")
            result[day] = row
        if len(result) == total:
            return result
        if not batch or len(result) > total:
            raise ValueError("Неполное число строк ISS")


def candles(get, symbol, interval, start, end):
    result = {}
    while True:
        data = get(BOARD + symbol + "/candles.json", interval=interval, start=len(result),
                   **{"from": start, "till": end})
        batch = rows(data, "candles")
        if not batch:
            return result
        for row in batch:
            ts = row["begin"]
            if not start <= ts[:10] <= end or ts in result or row["end"][:10] != ts[:10]:
                raise ValueError(f"Проверьте даты свечей {symbol} {ts}")
            result[ts] = row


def extract(archive, symbol):
    get = archive.get
    data = dict(card=security(get, symbol),
                old=history(get, symbol, 3, FROM, "2020-06-21"),
                main=history(get, symbol, 1, "2020-06-22", THROUGH),
                weekend=history(get, symbol, 5, "2025-01-01", THROUGH),
                daily=candles(get, symbol, 24, FROM, THROUGH),
                check=candles(get, symbol, 1, "2026-11-06", "2026-11-06"),
                tail=candles(get, symbol, 1, "2026-12-22", THROUGH))
    if not all(data.values()):
        raise ValueError(f"Нет части архива для {symbol}")
    return data


if __name__ == "__main__":
    source = Archive(HOME / "iss")
    for ticker in SYMBOLS:
        section = extract(source, ticker)
        print(ticker, {k: len(v) for k, v in section.items()}, len(source.requests), flush=True)
