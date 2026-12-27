"""Публичные справочные поля ISS. Не обращается к брокеру или к рабочей базе."""
from __future__ import annotations

from datetime import date, timedelta
import time

from core.tls import verified_session
from .snapshots import HOME, SYMBOLS, digest, encode, now

HOST = "https://iss.moex.com/iss/"
ISIN = {"SBER": "RU0009029540", "GAZP": "RU0007661625"}
BOARDS = {"SBER": "TQBR", "GAZP": "TQBR", "IMOEX2": "SNDX"}


def rows(data, key):
    block = data[key]
    if len(set(block["columns"])) != len(block["columns"]):
        raise ValueError("Повтор колонки ISS")
    return [dict(zip(block["columns"], row, strict=True)) for row in block["data"]]


def card(symbol, info, current):
    board = BOARDS[symbol]
    attrs = {item["name"]: item["value"] for item in rows(info, "description")}
    boards = [q for q in rows(info, "boards") if q["boardid"] == board and q["secid"] == symbol]
    params = rows(current, "securities")
    if (attrs["SECID"] != symbol or len(boards) != 1 or len(params) != 1
            or params[0]["SECID"] != symbol or params[0]["BOARDID"] != board):
        raise ValueError("Контур ISS не совпал")
    q = params[0]
    if symbol in ISIN and (q["ISIN"] != ISIN[symbol] or attrs["ISIN"] != ISIN[symbol]
                           or q["LOTSIZE"] <= 0 or q["MINSTEP"] <= 0):
        raise ValueError("Не подтверждены реквизиты бумаги")
    return {"id": ISIN.get(symbol, "MOEX:INDEX:IMOEX2"), "symbol": symbol, "board": board,
            "exchange": "MOEX", "engine": boards[0]["engine"], "market": boards[0]["market"],
            "board_name": boards[0]["title"], "listed": boards[0].get("listed_from"),
            "history_from": boards[0].get("history_from"), "issuer_id": attrs.get("EMITTER_ID"),
            "name": attrs["NAME"], "type": attrs["TYPE"], "tick": q.get("MINSTEP"),
            "lot": q.get("LOTSIZE"), "status": q.get("STATUS"), "currency": q["CURRENCYID"],
            "decimals": q["DECIMALS"], "observed": now().isoformat()}


def history(fetch, symbol, endpoint, session, until):
    start, dates, total = 0, {}, None
    no_quotes = []
    while True:
        fields = "BOARDID,SECID,TRADEDATE,TRADE_SESSION_DATE,TRADINGSESSION,CLOSE,NUMTRADES"
        data = fetch("history/" + endpoint, start=start, tradingsession=session,
                     **{"from": "2025-01-01" if session == 5 else "2000-01-01",
                        "till": until, "history.columns": fields})
        batch = rows(data, "history")
        cursor, = rows(data, "history.cursor")
        if (cursor["INDEX"] != start or total not in (None, cursor["TOTAL"])
                or (not batch and start < cursor["TOTAL"])):
            raise ValueError("Неполная или изменившаяся выгрузка ISS")
        total = cursor["TOTAL"]
        for row in batch:
            if row["SECID"] != symbol or row["BOARDID"] != BOARDS[symbol]:
                raise ValueError("Чужой торговый режим")
            if str(row["TRADINGSESSION"]) != str(session):
                raise ValueError(f"Вместо сессии {session} получена {row['TRADINGSESSION']}")
            day = row["TRADEDATE"]
            trading = row["TRADE_SESSION_DATE"]
            date.fromisoformat(day)
            if trading:
                date.fromisoformat(trading)
            if day in dates or day > until or (trading and trading < day):
                raise ValueError("Неоднозначная привязка сессии")
            dates[day] = trading or None
            if row["CLOSE"] is None or row.get("NUMTRADES") == 0:
                no_quotes.append(day)
        start += len(batch)
        if start >= total:
            if start != total:
                raise ValueError("Число строк отличается от паспорта ISS")
            return dates, no_quotes


def download(home=HOME):
    until = (now().date() - timedelta(days=1)).isoformat()
    result = {"until": until, "symbols": {}, "requests": []}
    with verified_session("Investor/market-data-M1") as session:
        def fetch(endpoint, **params):
            for delay in (0.12, 1, 3):
                time.sleep(delay)
                resp = session.get(HOST + endpoint, params={"iss.meta": "off", **params}, timeout=25)
                if resp.status_code not in {429, 502, 503, 504}:
                    break
            resp.raise_for_status()
            data = resp.json()
            result["requests"].append({"url": resp.url, "hash": digest(data), "observed": now().isoformat()})
            return data

        for symbol in SYMBOLS:
            market = "index" if symbol == "IMOEX2" else "shares"
            endpoint = f"engines/stock/markets/{market}/boards/{BOARDS[symbol]}/securities/{symbol}.json"
            info = fetch(f"securities/{symbol}.json")
            data = card(symbol, info, fetch(endpoint, **{"iss.only": "securities"}))
            data["sessions"] = {}
            data["no_quotes"] = {}
            data["limits"] = []
            for code in (3, 5):
                try:
                    dates, no_quotes = history(fetch, symbol, endpoint, code, until)
                    data["sessions"][str(code)] = dates
                    data["no_quotes"][str(code)] = no_quotes
                    print(symbol, "session", code, len(dates), flush=True)
                except (KeyError, ValueError) as exc:
                    data["limits"].append(f"ISS {code} · {exc}")
                    print(symbol, data["limits"][-1], flush=True)
            if symbol != "IMOEX2":
                response = fetch(f"securities/{symbol}/dividends.json")
                data["dividends_block"] = len(rows(response, "dividends")) if "dividends" in response else None
            result["symbols"][symbol] = data
    result["observed"] = now().isoformat()
    folder = home / "references"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (digest(result) + ".json")
    with path.open("xb") as stream:
        stream.write(encode(result))
    return path


if __name__ == "__main__":
    print(download())
