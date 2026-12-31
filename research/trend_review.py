"""Проверка признаков разворота на замороженных событиях H10. Без расчёта сделок."""
from collections import Counter
import json
from statistics import fmean

from research.exit_data import inputs
from research.rotation_data import segments
from research.rotation_study import PIVOTS, read
from research.structure_data import dataset
from trend_models.price_action import candles
from trend_models.rotation import confirm, direction


def relative(series, days, i):
    """Только завершённые дни календаря панели, без текущего дня в базе."""
    if i < 20:
        raise ValueError("Короткая история")
    base = fmean(series[d][4] for d in days[i-20:i])
    if base <= 0:
        raise ValueError("Нет базы для объёма")
    return series[days[i]][4] / base


def states(series, days):
    rows = candles((d, *series[d][:4]) for d in days)
    nodes = []
    for i in range(len(rows)):
        confirm(rows, i, nodes)
        yield direction(nodes)[0]


def select(events, number):
    """Первые события по каждой бумаге. Учитываем интервалы [t, t+20] до чтения исходов."""
    end = {}
    for e in sorted(events, key=lambda q: (q["day"], q["symbol"])):
        if e["kind"] != "return" or e["side"] * e["trend"] != -1:
            continue
        s, i = e["symbol"], number[e["day"]]
        if i > end.get(s, -1):
            end[s] = i + 20
            yield e


def observe(e, days, series, trends, i):
    """Удержание видно только на t+2. Исход оцениваем в одну и ту же дату t+20."""
    if days[i] != e["day"] or trends[i] != e["trend"]:
        raise ValueError("Дата или состояние H10 не совпали")
    if i + 20 >= len(days):
        return None
    sign, ref = e["side"], e["ref"]
    if sign * (series[days[i]][3] - ref) <= 0:
        raise ValueError("Возврата за границу нет")
    held = all(sign * (series[d][3] - ref) > 0 for d in days[i+1:i+3])
    return dict(symbol=e["symbol"], day=days[i], until=days[i+20], side=sign, pa=bool(e["pa"]),
                rvol=relative(series, days, i), held=held, turn=trends[i+20] == sign,
                mixed=trends[i+20] == 0, lag=e["lag"], ref=ref, breach=e["breach"],
                closes=[series[d][3] for d in days[i:i+3]], check=days[i+2])


def summary(rows):
    def count(group):
        return dict(n=len(group), turn=sum(r["turn"] for r in group),
                    mixed=sum(r["mixed"] for r in group))

    def split(group):
        return {key: count([r for r in group if flag(r)]) for key, flag in (
            ("total", lambda r: True),
            ("normal", lambda r: r["rvol"] < 1.5), ("high", lambda r: r["rvol"] >= 1.5),
            ("no_hold", lambda r: not r["held"]), ("hold", lambda r: r["held"]),
            ("hold_normal", lambda r: r["held"] and r["rvol"] < 1.5),
            ("hold_high", lambda r: r["held"] and r["rvol"] >= 1.5),
            ("no_pa", lambda r: not r["pa"]), ("pa", lambda r: r["pa"]))}

    return dict(all=split(rows), up=split([r for r in rows if r["side"] == 1]),
                down=split([r for r in rows if r["side"] == -1]),
                early=split([r for r in rows if r["day"] < "2024"]),
                late=split([r for r in rows if r["day"] >= "2024"]))


def review():
    archive = read("pivots", PIVOTS)
    bars, panel = dataset(), inputs()
    calendar = panel["dates"]
    if calendar != bars["days"]:
        raise ValueError("Календари различаются")
    possible = [q for q in archive["records"] if q["kind"] == "return"]
    opposite = [q for q in possible if q["side"] * q["trend"] == -1]
    chosen = list(select(opposite, {d:i for i,d in enumerate(calendar)}))
    pending = {(q["symbol"], q["day"]): q for q in chosen}
    expected = {q["id"]:q["x"]["relative"] for q in archive["items"]}
    ozon = {q["day"]:q for q in archive["ozon"]}
    rows, gaps, example = [], [], []
    for s, stream in sorted(bars["streams"].items()):
        # Уровни H10 даны в исторической шкале H8, в т.ч. до дробления.
        # Число акций берём из дневной панели, как в adaptive_data.context.
        series = {d: [bar["open"], bar["high"], bar["low"], bar["close"],
                      panel["series"][s][d][4]] for d, bar in stream.items()}
        for days in segments(stream, calendar, panel["segments"][s]):
            if not any((s,d) in pending or (s == "OZON" and d in ozon) for d in days):
                continue
            trend = list(states(series, days))
            for i, d in enumerate(days):
                if s == "OZON" and d in ozon:
                    q = ozon[d]
                    if q["trend"] != trend[i] or [q[k] for k in ("open","high","low","close")] != series[d][:4]:
                        raise ValueError("Расхождение с графиком H10")
                    example.append(dict(q, volume=series[d][4], rvol=relative(series, days, i)))
                if (s,d) not in pending:
                    continue
                e = pending.pop((s,d))
                result = observe(e, days, series, trend, i)
                if result is None:
                    gaps.append(e["id"])
                    continue
                if round(result["rvol"], 9) != expected[e["id"]]:
                    raise ValueError("Расхождение объёма с H10")
                rows.append(result)
    if pending or len(example) != len(ozon) or len(rows) + len(gaps) != len(chosen):
        raise ValueError("Не все сигналы найдены")
    audit = dict(returns=len(possible), opposite=len(opposite), selected=len(chosen), gaps=gaps,
                 symbols=len({r["symbol"] for r in rows}), years=Counter(r["day"][:4] for r in rows),
                 first=min(r["day"] for r in rows), last=max(r["day"] for r in rows),
                 through=max(r["until"] for r in rows))
    counts = summary(rows)
    counts["years"] = {y:summary([r for r in rows if r["day"][:4] == y])["all"]
                       for y in sorted(audit["years"])}
    return dict(audit=audit, counts=counts, observations=rows, ozon=example)


if __name__ == "__main__":
    report = review()
    print(json.dumps({k:report[k] for k in ("audit", "counts")}, ensure_ascii=False, indent=2))
