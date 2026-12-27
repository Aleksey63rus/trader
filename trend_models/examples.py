"""Ручные ответы из docs/M3_PROTOCOL.md. Котировки условные."""
from datetime import date, timedelta

from .rules import MODELS, START, timeline

CASES = (
    ("Рост", [110], ["enter"] * 3, [10, 100.2, 100.05, 100, 100], "aligned"),
    ("Падение", [110, 80], ["exit"] * 3, [-20, 99.8, 99.95, 111, 100], "inactive"),
    ("Боковик", [100], ["flat"] * 3, [0, 100, 100, 100, 100], "inactive"),
    ("Ложный пробой", [110, 99], ["exit", "hold", "exit"], [-1, 100.18, 100.045, 111, 100], "conflict"),
    ("Пропуск", [None, 110], ["unknown"] * 3, [None] * 5, "incomplete"),
)


def fixture(tail, n=200):
    bars, absences = [], []
    for i, price in enumerate([100] * n + tail):
        day = (date.fromisoformat(START) + timedelta(days=i)).isoformat()
        if price is None:
            absences.append(dict(date=day, reason="missing"))
            continue
        step = int(i >= n)
        bars.append(dict(date=day, open=price, close=price, high=price+step, low=price-step,
                         source="fixture", sessions=["3"], valid=True))
    return bars, absences


def checks():
    outputs = []
    for name, tail, states, numbers, group in CASES:
        row = timeline(*fixture(tail))[-1]
        got = [row["models"][key]["state"] for key in MODELS]
        features = {k: v for model in row["models"].values() for k, v in model["features"].items()}
        values = [features.get(k) for k in ("percent", "sma50", "sma200", "high20", "low10")]
        outputs.append(dict(name=name, tail=tail, expected=states, actual=got, numbers=numbers, values=values,
                            ok=got == states and values == numbers and row["group"]["status"] == group))
    return outputs
