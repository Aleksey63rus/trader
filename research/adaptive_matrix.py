"""Дополнительный анализ H5-A после основной проверки. Не меняет выбор в выпуске."""
import numpy as np

from research.adaptive_report import conditions, label, load, paired, split
from trend_models.adaptive_exit import CONTROL, PAIRS, utility


def conditional(train, test):
    """Один кандидат на условие, выбранный только на прошлых исходах."""
    if max(c["end"] for c in train) >= min(c["day"] for c in test):
        raise ValueError("Пересечение периодов")
    segments = {**conditions(), "Сигнал средних 50/200": lambda x: x["average"]}
    for name, matches in segments.items():
        old = [c for c in train if matches(c["x"])]
        new = [c for c in test if matches(c["x"])]
        if not old or not new:
            continue
        sample = np.array([c["r"][:len(PAIRS)] for c in old])
        candidate = int(utility(sample).mean(axis=0).argmax())
        bench = np.array([c["r"][CONTROL] for c in new])
        observed = np.array([c["r"][candidate] for c in new])
        bounds, _, count = paired(new, (observed - bench)[:, None])
        yield dict(group=name, train=len(old), n=len(new), quarters=count,
                   method=candidate, title=label(candidate), control=bench.mean(),
                   result=observed.mean(), delta=bounds[0]["delta"],
                   lo=bounds[0]["lo"], hi=bounds[0]["hi"])


def movement(test):
    """Только пояснение механизма. Разбиение по будущей траектории запрещено на входе."""
    paths = [c["outcomes"] for c in test]
    # Общий ориентир — один фиксированный SL без дополнительного сопровождения.
    for low, high in ((0, 1), (1, 2), (2, 3), (3, float("inf"))):
        part = [p for p in paths if low <= p[0]["mfe"] < high]
        if part:
            yield low, len(part), {mode: np.mean([p[PAIRS.index(("pct", mode))]["r"] for p in part])
                                  for mode in ("even", "give30", "profit", "relay")}


if __name__ == "__main__":
    past, future = split(load()["cases"], 2024, 2026)
    for row in conditional(past, future):
        print(row)
    for bucket in movement(future):
        print(bucket)
