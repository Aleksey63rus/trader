"""Сохранить независимые ответы ISS и сверить спорные значения IMOEX2 без исправления базы."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import requests

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "markets" / "IMOEX2.sqlite"
CA = ROOT / "data" / "certs" / "investor_ca_bundle.pem"
OUTPUT = ROOT / "research" / "imoex2_ohlc_audit_v1"
DAYS = ("2025-07-07", "2025-07-21", "2025-08-25", "2025-09-08", "2025-11-17", "2026-03-02")
URLS = {
    "candles": "https://iss.moex.com/iss/engines/stock/markets/index/securities/IMOEX2/candles.json",
    "history": "https://iss.moex.com/iss/history/engines/stock/markets/index/securities/IMOEX2.json",
}


def aggregate(rows: list[tuple]) -> dict | None:
    if not rows:
        return None
    values = [row[6] for row in rows]
    return {"bars": len(rows), "first_ts": rows[0][0], "last_ts": rows[-1][0],
            "open": rows[0][1], "high": max(row[2] for row in rows), "low": min(row[3] for row in rows),
            "close": rows[-1][4], "volume": sum(row[5] for row in rows),
            "value": sum(values) if all(value is not None for value in values) else None}


def local_rows() -> dict:
    conn = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    result = {}
    try:
        conn.execute("BEGIN")
        for day in DAYS:
            end = (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat()
            frames = {}
            for tf in ("D", "1H", "10M", "1M"):
                rows = conn.execute("SELECT ts,open,high,low,close,volume,value FROM candles "
                                    "WHERE timeframe=? AND ts >= ? AND ts < ? ORDER BY ts", (tf, day, end)).fetchall()
                frames[tf] = aggregate(rows)
            result[day] = frames
        conn.commit()
    finally:
        conn.close()
    return result


def _records(raw: bytes, key: str) -> list[dict]:
    payload = json.loads(raw.decode("utf-8"))[key]
    return [dict(zip(payload["columns"], row)) for row in payload["data"]]


def main() -> None:
    if not DB.is_file() or not CA.is_file():
        raise SystemExit("Нет исходной базы индекса или доверенного набора сертификатов.")
    local = local_rows()
    folder = OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    findings = []
    with requests.Session() as session:
        for day in DAYS:
            records = {}
            sources = []
            for kind, url in URLS.items():
                params = {"from": day, "till": day, "iss.meta": "off"}
                if kind == "candles":
                    params["interval"] = 24
                response = session.get(url, params=params, verify=str(CA), timeout=30)
                response.raise_for_status()
                if "json" not in response.headers.get("Content-Type", "").lower():
                    raise ValueError("ISS вернул ответ не в формате JSON")
                raw = response.content
                records[kind] = _records(raw, kind)
                name = f"{day}-{kind}.json"
                (folder / name).write_bytes(raw)
                sources.append({"file": name, "url": response.url, "sha256": hashlib.sha256(raw).hexdigest()})
            day_local = local[day]
            daily = day_local["D"]
            if daily is None or daily["bars"] != 1:
                raise ValueError(f"Нет одной дневной свечи за {day}")
            candles = records["candles"]
            history = [row for row in records["history"] if row.get("SECID") == "IMOEX2" and row.get("TRADEDATE") == day]
            if len(candles) != 1 or len(history) != 1:
                raise ValueError(f"ISS вернул не одну строку для {day}")
            iss_same = all(math.isclose(float(daily[key]), float(candles[0][key]), abs_tol=1e-8)
                           and math.isclose(float(daily[key]), float(history[0][key.upper()]), abs_tol=1e-8)
                           for key in ("open", "high", "low", "close"))
            findings.append({"date": day, "local": day_local, "daily_matches_both_iss_endpoints": iss_same,
                             "open_outside_daily_range": not daily["low"] <= daily["open"] <= daily["high"],
                             "sources": sources})
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "symbol": "IMOEX2", "days": findings,
              "note": "Оба сетевых ответа и локальные внутридневные свечи происходят от ISS; "
                      "это разные представления одного источника, а не независимое подтверждение. "
                      "Причина расхождения не установлена; правильное дневное открытие не выбирается."}
    with (folder / "report.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print("Отчёт:", folder / "report.json")
    print("Дат:", len(findings), "; открытие вне диапазона:", sum(x["open_outside_daily_range"] for x in findings))
    print("Оба представления ISS совпадают с дневной базой:", sum(x["daily_matches_both_iss_endpoints"] for x in findings))


if __name__ == "__main__":
    main()
