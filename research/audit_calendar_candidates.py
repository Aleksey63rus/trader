"""Сохранить ответы ISS по датам, отмеченным календарной сверкой как требующие внимания."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import requests

ROOT = Path(__file__).resolve().parents[1]
CA = ROOT / "data" / "certs" / "investor_ca_bundle.pem"
OUTPUT = ROOT / "research" / "calendar_candidate_audit_v1"
CASES = (
    ("T", "shares", "2026-04-11", "2026-04-16"),
    ("T", "shares", "2026-11-07", "2026-11-08"),
    ("SAGO", "shares", "2026-02-23", "2026-02-23"),
    ("SAGO", "shares", "2026-04-11", "2026-04-11"),
    ("SAGO", "shares", "2026-06-14", "2026-06-14"),
    ("SAGO", "shares", "2026-07-04", "2026-07-04"),
    ("IMOEX2", "index", "2026-05-01", "2026-05-01"),
)


def main() -> None:
    if not CA.is_file():
        raise SystemExit("Нет доверенного набора сертификатов для проверки ISS.")
    folder = OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    findings = []
    with requests.Session() as session:
        for symbol, market, start, end in CASES:
            path = ROOT / "data" / "markets" / f"{symbol}.sqlite"
            conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
            try:
                rows = conn.execute(
                    "SELECT timeframe,substr(ts,1,10),count(*),sum(volume) FROM candles "
                    "WHERE ts >= ? AND ts < ? GROUP BY timeframe,substr(ts,1,10) ORDER BY 2,1",
                    (start, (date.fromisoformat(end) + timedelta(days=1)).isoformat()),
                ).fetchall()
            finally:
                conn.close()
            sources, iss = [], {}
            for interval, tf in ((24, "D"), (60, "1H")):
                url = f"https://iss.moex.com/iss/engines/stock/markets/{market}/securities/{symbol}/candles.json"
                response = session.get(url, params={"from": start, "till": end, "interval": interval,
                                                     "iss.meta": "off"}, verify=str(CA), timeout=30)
                response.raise_for_status()
                if "json" not in response.headers.get("Content-Type", "").lower():
                    raise ValueError("ISS вернул ответ не в формате JSON")
                payload = response.json()["candles"]
                records = [dict(zip(payload["columns"], row)) for row in payload["data"]]
                iss[tf] = {"bars": len(records), "dates": sorted({row["begin"][:10] for row in records})}
                name = f"{symbol}-{start}-{end}-{tf}.json"
                (folder / name).write_bytes(response.content)
                sources.append({"url": response.url, "file": name,
                                "sha256": hashlib.sha256(response.content).hexdigest()})
            findings.append({"symbol": symbol, "from": start, "through": end, "iss": iss,
                             "local": [{"timeframe": r[0], "date": r[1], "bars": r[2], "volume": r[3]} for r in rows],
                             "sources": sources})
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "cases": findings,
              "note": "Пустой ответ ISS не доказывает отсутствия сделок: возможны ограничения инструмента, "
                      "площадки или источника. Сохранённые ответы и локальные данные не исправляются этим аудитом."}
    with (folder / "report.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    for item in findings:
        print(item["symbol"], item["from"], item["through"], "ISS D/1H:",
              item["iss"]["D"]["bars"], item["iss"]["1H"]["bars"])
    print("Report:", folder / "report.json")


if __name__ == "__main__":
    main()
