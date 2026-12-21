"""Создать отдельный снимок T с подтверждёнными свечами 7–8 ноября 2026 г.

Рабочая база открывается только для чтения. Программа не переключает приложение
на полученный снимок и не изменяет исследовательские журналы.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "markets" / "T.sqlite"
OUTPUT = ROOT / "data" / "market_versions" / "T"
CA_BUNDLE = ROOT / "data" / "certs" / "investor_ca_bundle.pem"
ISS_URL = "https://iss.moex.com/iss/engines/stock/markets/shares/securities/T/candles.json"
DAYS = ("2026-11-07", "2026-11-08")


def parse_payload(raw: bytes, timeframe: str) -> list[tuple]:
    payload = json.loads(raw.decode("utf-8"))["candles"]
    columns = payload["columns"]
    required = {"begin", "open", "high", "low", "close", "volume", "value"}
    if not required.issubset(columns) or len(columns) != len(set(columns)):
        raise ValueError("ISS не вернул ожидаемые поля свечей")
    found = []
    for values in payload["data"]:
        if len(values) != len(columns):
            raise ValueError("Неполная строка ISS")
        record = dict(zip(columns, values))
        stamp = datetime.fromisoformat(record["begin"])
        if stamp.tzinfo is not None or stamp.date().isoformat() not in DAYS:
            raise ValueError("ISS вернул свечу вне запрошенного периода")
        if (timeframe == "D" and stamp.time().isoformat() != "00:00:00") or (
            timeframe == "1H" and (stamp.minute or stamp.second or stamp.microsecond)
        ):
            raise ValueError("Неверная граница свечи ISS")
        numbers = [float(record[field]) for field in ("open", "high", "low", "close", "volume", "value")]
        op, high, low, close, volume, value = numbers
        if (not all(math.isfinite(x) for x in numbers) or min(op, high, low, close) <= 0
                or low > min(op, close) or high < max(op, close) or volume < 0 or value < 0):
            raise ValueError("Некорректные OHLCV в ответе ISS")
        source = "ISS candles interval " + ("24" if timeframe == "D" else "60")
        found.append((timeframe, stamp.strftime("%Y-%m-%d %H:%M:%S"), *numbers, source))
    found.sort(key=lambda row: row[1])
    if len({row[1] for row in found}) != len(found):
        raise ValueError("Повтор времени в ответе ISS")
    return found


def _matches_daily(daily: tuple, parts: list[tuple]) -> bool:
    if not parts:
        return False
    expected = (parts[0][2], max(row[3] for row in parts), min(row[4] for row in parts),
                parts[-1][5], sum(row[6] for row in parts), sum(row[7] for row in parts))
    return all(math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)
               for a, b in zip(daily[2:8], expected))


def validated_rows(daily_raw: bytes, hourly_raw: bytes) -> tuple[list[tuple], list[tuple]]:
    daily, hourly = parse_payload(daily_raw, "D"), parse_payload(hourly_raw, "1H")
    if [row[1][:10] for row in daily] != list(DAYS):
        raise ValueError("ISS не вернул по одной дневной свече за каждую дату")
    for day, row in zip(DAYS, daily):
        parts = [item for item in hourly if item[1][:10] == day]
        if not _matches_daily(row, parts):
            raise ValueError(f"Часовые свечи и дневная свеча ISS за {day} не совпали")
    return daily, hourly


def _fingerprint(conn: sqlite3.Connection, *, exclude_days: bool = False) -> str:
    query = "SELECT * FROM candles WHERE timeframe IN ('D','1H')"
    if exclude_days:
        query += " AND NOT (ts >= '2026-11-07' AND ts < '2026-11-09')"
    query += " ORDER BY timeframe, ts"
    digest = hashlib.sha256()
    for row in conn.execute(query):
        digest.update((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                       + "\n").encode("utf-8"))
    return digest.hexdigest()


def _update_copy_metadata(conn: sqlite3.Connection) -> None:
    counts = dict(conn.execute("SELECT timeframe, count(*) FROM candles GROUP BY timeframe"))
    for key in ("counts", "quality"):
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if not row:
            continue
        value = json.loads(row[0])
        for tf in ("D", "1H"):
            if key == "counts":
                value[tf] = counts[tf]
            elif tf in value:
                stats = conn.execute(
                    "SELECT count(*), sum(CASE WHEN strftime('%w',ts) IN ('0','6') THEN 1 ELSE 0 END), "
                    "sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) FROM candles WHERE timeframe=?", (tf,)
                ).fetchone()
                value[tf].update(bars=stats[0], weekend_bars=stats[1], value_present=stats[2])
        conn.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(value, ensure_ascii=False), key))
    conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", (
        "snapshot_correction_2026_11_07_08",
        "Версионированная копия: D и 1H дополнены по ISS; исходная база и сохранённые 2H/4H не изменены."
    ))


def stage_copy(source: Path, destination: Path, daily: list[tuple], hourly: list[tuple]) -> dict:
    """Создаёт новую копию; если входная база не совпадает с ожиданиями, остановится."""
    if not source.is_file() or source.resolve() == destination.resolve():
        raise ValueError("Некорректная исходная или целевая база")
    source_uri = source.resolve().as_uri() + "?mode=ro"
    with source.open("rb"):
        pass
    # Исключительное создание гарантирует, что никакая готовая база не перезапишется.
    with destination.open("xb"):
        pass
    src = sqlite3.connect(source_uri, uri=True, timeout=30)
    dst = sqlite3.connect(destination, timeout=30)
    try:
        src.backup(dst)
        metadata = dict(dst.execute("SELECT key,value FROM meta"))
        if any(metadata.get(key) != value for key, value in (("ticker", "T"), ("engine", "stock"), ("market", "shares"))):
            raise ValueError("Копия относится не к ожидаемому инструменту T")
        old_counts = dict(dst.execute("SELECT timeframe,count(*) FROM candles GROUP BY timeframe"))
        previous = dst.execute("SELECT count(*) FROM candles WHERE timeframe IN ('D','1H') "
                               "AND ts >= '2026-11-07' AND ts < '2026-11-09'").fetchone()[0]
        if previous:
            raise ValueError("В исходной базе уже есть дневные или часовые строки на выбранные даты")
        base_hash = _fingerprint(dst)
        comparisons = []
        for day, day_row in zip(DAYS, daily):
            next_day = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
            ten_minutes = dst.execute(
                "SELECT timeframe,ts,open,high,low,close,volume,value,source FROM candles "
                "WHERE timeframe='10M' AND ts >= ? AND ts < ? ORDER BY ts", (day, next_day)
            ).fetchall()
            if not _matches_daily(day_row, ten_minutes):
                raise ValueError(f"Сохранённые 10-минутные свечи за {day} не подтвердили дневную свечу")
            comparisons.append({"date": day, "ten_minute_bars": len(ten_minutes),
                                "volume": day_row[6], "ohlcv_agrees": True})
        dst.executemany("INSERT INTO candles(timeframe,ts,open,high,low,close,volume,value,source) "
                        "VALUES (?,?,?,?,?,?,?,?,?)", daily + hourly)
        _update_copy_metadata(dst)
        new_counts = dict(dst.execute("SELECT timeframe,count(*) FROM candles GROUP BY timeframe"))
        expected_counts = Counter(old_counts)
        expected_counts.update({"D": len(daily), "1H": len(hourly)})
        if new_counts != dict(expected_counts) or _fingerprint(dst, exclude_days=True) != base_hash:
            raise ValueError("Копия отличается от исходной за пределами добавленных свечей")
        candidate_hash = _fingerprint(dst)
        dst.commit()
        if dst.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Проверка целостности копии не пройдена")
        return {"base_d_1h_sha256": base_hash, "candidate_d_1h_sha256": candidate_hash,
                "counts_before": old_counts, "counts_after": new_counts,
                "local_ten_minute_checks": comparisons}
    finally:
        dst.close()
        src.close()


def main() -> None:
    if not CA_BUNDLE.is_file():
        raise SystemExit("Нет локального доверенного набора сертификатов для проверки ISS.")
    responses = []
    with requests.Session() as session:
        for interval in (24, 60):
            response = session.get(ISS_URL, params={"interval": interval, "from": DAYS[0], "till": DAYS[-1],
                                                    "iss.meta": "off"}, verify=str(CA_BUNDLE), timeout=30)
            response.raise_for_status()
            if "json" not in response.headers.get("Content-Type", "").lower():
                raise ValueError("ISS вернул ответ не в формате JSON")
            responses.append(response)
    daily, hourly = validated_rows(responses[0].content, responses[1].content)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    folder = OUTPUT / run_id
    folder.mkdir(parents=True, exist_ok=False)
    for name, response in zip(("iss_daily.json", "iss_hourly.json"), responses):
        (folder / name).write_bytes(response.content)
    partial = folder / "T.sqlite.partial"
    validation = stage_copy(SOURCE, partial, daily, hourly)
    final = folder / "T.sqlite"
    partial.rename(final)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "symbol": "T",
                "status": "isolated_snapshot_not_active", "original": str(SOURCE),
                "candidate": str(final), "dates": list(DAYS), "added_daily": len(daily),
                "added_hourly": len(hourly), "validation": validation,
                "sources": [{"url": r.url, "sha256": hashlib.sha256(r.content).hexdigest(),
                             "file": name} for name, r in zip(("iss_daily.json", "iss_hourly.json"), responses)],
                "note": "Исходная база и исследования не изменены. Сохранённые 2H/4H не пересобраны; "
                        "рабочий график формирует их из 1H. Минутные ряды не менялись."}
    with (folder / "manifest.json").open("x", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)
    print("Изолированный снимок:", final)
    print("Добавлено дневных:", len(daily), "; часовых:", len(hourly))
    print("Рабочая база и выполняемые исследования не переключались.")


if __name__ == "__main__":
    main()
