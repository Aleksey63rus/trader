"""Расписание российского рынка акций TQBR в МСК. Границы интервалов справа открыты."""
from dataclasses import dataclass
from datetime import date

from market_data.m5_iss import FROM, THROUGH


@dataclass(frozen=True)
class Hours:
    start: str
    end: str
    morning: bool = False
    evening: str = ""
    weekend: bool = False

    def contains(self, minute):
        return self.start <= minute < self.end

    def phase(self, minute):
        if self.contains(minute):
            return "weekend" if self.weekend else "primary"
        if self.morning and "07:00" <= minute < ("09:00" if self.start == "09:00" else "10:00"):
            return "morning"
        if self.evening and self.evening <= minute < "23:50":
            return "evening"
        return None


# Дата, режим, первичное сообщение. Допуск отдельных бумаг и факт сессии проверяются отдельно.
CHANGES = (
    ("2020-06-22", "Вечерняя сессия с 19:00 до 23:50", "n29024"),
    ("2021-12-06", "Утренняя сессия с 06:50, включая аукцион", "n38437"),
    ("2022-02-25", "Отмена утренней сессии", "n41782"),
    ("2022-03-24", "Возобновление для 33 акций, торговый период 10:00–13:40", "n45532"),
    ("2022-03-31", "Торговый период 10:00–18:40", "n46282"),
    ("2022-09-12", "Возобновление вечерней сессии, торговый период с 19:05", "n51095"),
    ("2024-11-07", "Разовый перенос. Аукцион в 12:00, основные торги с 12:10", "n74622"),
    ("2025-01-27", "Возобновление утренней сессии акций с 06:50", "n77059"),
    ("2025-03-01", "Выходные. В первый день торги с 14:10, обычно с 10:00", "n77931"),
    ("2025-09-22", "Вечерний торговый период с 19:00 без прежнего аукциона",
     "https://fs.moex.com/f/22847/izmenenie-v-raspisanii-na-rynke-akciy-2209.pdf"),
    ("2026-03-23", "Торговый период до 18:55, аукцион закрытия 18:55–19:00", "n97596"),
    ("2026-09-14", "Основная сессия с 09:00, без утреннего допуска аукцион до 09:10", "n103379"),
)


def hours(day, *, primary, weekend=False, morning=True, evening=True):
    """Только на подтверждённую дату и тип сессии ISS, без догадок по дню недели.

    morning и evening задают допуск инструмента. До 2020 года код 3 служит
    приближением основной сессии. Наличие минуты проверяется независимо.
    """
    if date.fromisoformat(day).isoformat() != day or not FROM <= day <= THROUGH:
        raise ValueError("Дата вне проверенной истории")
    if primary and weekend:
        raise ValueError("Неоднозначный тип сессии")
    if not (primary or weekend) or "2022-02-28" <= day < "2022-03-24":
        return None
    if weekend:
        if day < "2025-03-01":
            raise ValueError("Проверьте код сессии выходного дня")
        return Hours("14:10" if day == "2025-03-01" else "10:00", "19:00", weekend=True)
    if day == "2024-11-07":
        return Hours("12:10", "18:40", evening="19:05" if evening else "")
    if "2022-03-24" <= day <= "2022-03-30":
        return Hours("10:00", "13:40")
    am = morning and ("2021-12-06" <= day < "2022-02-25" or day >= "2025-01-27")
    pm = evening and ("2020-06-22" <= day < "2022-02-28" or day >= "2022-09-12")
    start = "10:00" if day < "2026-09-14" else ("09:00" if am else "09:10")
    end = "18:40" if day < "2026-03-23" else "18:55"
    return Hours(start, end, am, ("19:05" if day < "2025-09-22" else "19:00") if pm else "")
