"""Создать новый неизменяемый каталог расписания 2026 г. из объявлений Мосбиржи."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "calendars" / "moex-session-evidence-v2.json"
NEW = ROOT / "data" / "calendars" / "moex-session-evidence-v4.json"


def build() -> dict:
    previous = json.loads(OLD.read_text(encoding="utf-8"))
    sources = previous["sources"]
    sources["weekends_annual"] = {
        "title": "Расписание выходных сессий в 2026 году",
        "url": "https://www.moex.com/n95564?nt=0", "published_on": "2025-11-25"}
    sources["holidays_annual"] = {
        "title": "Изменённое расписание торгов в праздники 2026 года",
        "url": "https://www.moex.com/n96571?nt=0", "published_on": "2025-12-30"}
    # Перечень из годового объявления. Декабрьские 5–6 перенесены ниже
    # на основании более позднего объявления от 4 сентября 2026 г.
    annual_closed = {
        "2026-01-03", "2026-01-04", "2026-01-10", "2026-01-11",
        "2026-02-14", "2026-02-15", "2026-03-07", "2026-03-08",
        "2026-03-21", "2026-03-22", "2026-05-09", "2026-05-10",
        "2026-06-20", "2026-06-21", "2026-08-01", "2026-08-02",
        "2026-08-15", "2026-08-16", "2026-09-12", "2026-09-13",
        "2026-10-24", "2026-10-25",
    }
    shifted_closed = {"2026-11-28", "2026-11-29"}
    shifted_open = {"2026-12-05", "2026-12-06"}
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(365)]
    weekends = {day.isoformat() for day in days if day.weekday() >= 5}
    if not (annual_closed | shifted_closed | shifted_open).issubset(weekends):
        raise ValueError("Объявленное исключение не является выходным")
    standard_open = sorted(weekends - annual_closed - shifted_closed - shifted_open)
    weekdays_nov = [day.isoformat() for day in days if day.month == 11 and day.weekday() < 5 and day.day != 4]
    weekdays_dec = [day.isoformat() for day in days if day.month == 12 and day.weekday() < 5 and day.day != 31]
    both = ["stock", "futures"]
    entries = [
        {"dates": standard_open, "markets": both, "status": "open", "start": "09:50", "end": "19:00", "sources": ["weekends_annual"]},
        {"dates": sorted(annual_closed), "markets": both, "status": "closed", "sources": ["weekends_annual"]},
        {"dates": sorted(shifted_closed), "markets": both, "status": "closed", "sources": ["weekend_change", "november"]},
        {"dates": sorted(shifted_open), "markets": both, "status": "open", "start": "09:50", "end": "19:00", "sources": ["weekend_change"]},
        {"dates": ["2026-01-01", "2026-01-02", "2026-01-07"], "markets": both,
         "status": "closed", "sources": ["holidays_annual"]},
        {"dates": ["2026-12-31"], "markets": both, "status": "closed", "sources": ["holidays_annual", "december"]},
        {"dates": ["2026-01-05", "2026-01-06", "2026-01-08", "2026-01-09", "2026-03-09", "2026-05-11"],
         "markets": both, "status": "open", "sources": ["holidays_annual"]},
        {"dates": ["2026-02-23"], "markets": both, "status": "open", "start": "09:50", "end": "19:00", "sources": ["holidays_annual"]},
        {"dates": ["2026-05-01", "2026-06-12"], "markets": ["stock"], "status": "open", "start": "09:50", "end": "19:00", "sources": ["holidays_annual", "holiday_hours"]},
        {"dates": ["2026-05-01", "2026-06-12"], "markets": ["futures"], "status": "open", "start": "09:50", "end": "23:50", "sources": ["holidays_annual", "holiday_hours"]},
        {"dates": ["2026-11-04"], "markets": ["stock"], "status": "open", "start": "09:50", "end": "19:00", "trading_date": "2026-11-05", "sources": ["november", "holiday_hours", "holiday_trade_date"]},
        {"dates": ["2026-11-04"], "markets": ["futures"], "status": "open", "start": "09:50", "end": "23:50", "trading_date": "2026-11-05", "sources": ["november", "holiday_hours", "holiday_trade_date"]},
        {"dates": weekdays_nov, "markets": both, "status": "open", "sources": ["november"]},
        {"dates": weekdays_dec, "markets": both, "status": "open", "sources": ["december"]},
        {"dates": standard_open, "markets": ["index"], "status": "open", "start": "10:00", "end": "19:00", "sources": ["weekends_annual", "index_weekend"]},
        {"dates": sorted(shifted_open), "markets": ["index"], "status": "open", "start": "10:00", "end": "19:00", "sources": ["weekend_change", "index_weekend", "index_changes"]},
        # До объявления о расчёте во всех дополнительных сессиях с 26 сентября
        # сам факт праздничной сессии акций не доказывает расчёт IMOEX2.
        {"dates": ["2026-11-04"], "markets": ["index"], "status": "open", "sources": ["november", "index_changes"]},
    ]
    return {"version": "moex-session-evidence-v4", "checked_on": "2026-12-20",
            "description": "Опубликованное расписание выходных и праздников 2026 года и будних дней ноября–декабря. "
                           "Остальные даты не предполагаются. Сведения не подтверждают сделку по инструменту. "
                           "Категория index относится к IMOEX2; часы для обычных сессий не устанавливаются.",
            "sources": sources, "entries": entries}


def main() -> None:
    data = build()
    with NEW.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    print("Created:", NEW)


if __name__ == "__main__":
    main()
