"""Дополнительная проверка H12 на едином пересечении четырёх интервалов."""
from pathlib import Path
import sys

from market_data.snapshots import digest
from research.m1 import save, csv_bytes
from research.pulse_config import read
from research.pulse_release import STUDY, VOLUME
from research.rotation_mix import FEES,inputs
from research.rotation_study import read as h10,PIVOTS
from research.rotation_tape import tapes
from research.transition_study import DIRECTIONS, Scenario, simulate
from trend_models.pulse import SIZES


def cohort(measures, symbols):
    features = {}
    for row in measures:
        if row["symbol"] in symbols and row["phase"]=="return" and row["rvol"] is not None:
            features.setdefault(row["id"],{})[row["size"]] = row
    return {k:rows for k,rows in features.items() if set(rows)==set(SIZES)}


def compare():
    iv = read("intraday",VOLUME)
    a = read("study",STUDY)
    if a["volume"]!=VOLUME:
        raise ValueError("Другие источники H12")
    available = cohort(iv["rows"],{q["symbol"] for q in iv["scope"] if q["local"]})
    b,m,_ = inputs()
    x = h10("pivots",PIVOTS)
    if tapes(m)[1]!=x["links"] or b["dates"]!=a["dates"]:
        raise ValueError("Смена среза H10")
    cases = [q for q in x["items"] if q["id"] in available]
    if len(cases)!=len(available) or len(cases)!=431:
        raise ValueError("Изменение общей выборки")
    rows = []
    for p in ("C","all","2022"):
        dates = b["dates"][p]
        for n in (0,*SIZES):
            selected = [q for q in cases if not n or (available[q["id"]][n]["spike"]
                        and available[q["id"]][n]["reaction"])]
            if n and any(available[q["id"]][n]["day"]!=q["day"] or q["start"]<=q["day"]
                         for q in selected):
                raise ValueError("Время сигнала")
            for f in FEES:
                for s in DIRECTIONS:
                    result = simulate(m,Scenario("comparison",selected),f,dates,s)[0]
                    rows.append(dict(Период={"all":"2017–2026","C":"2024–2026","2022":"2022"}[p],
                        Тариф="Инвестор" if f=="investor" else "Трейдер",
                        Счёт={"both":"Общий","long":"Long","short":"Short"}[s],
                        Отбор=str(n)+"М" if n else "Все",
                        Заявки=result["signals"],Сделки=result["n"],Доход_проценты=result["pct"],
                        Просадка_проценты=result["dd"],Капитал=result["nav"],
                        Средний_R=result["avg_r"],Доля_хода=result["capture"]))
    return rows


if __name__=="__main__":
    result = compare()
    raw = csv_bytes(result)
    folder = Path(sys.argv[1])
    target = folder/"H12_intervals.csv"
    if not target.exists() and "--verify" not in sys.argv:
        save(target,raw)
    if target.read_bytes()!=raw:
        raise ValueError("Изменился результат")
    print(digest(result),len(result))
