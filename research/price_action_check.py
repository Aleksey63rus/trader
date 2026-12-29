"""Дополнительный разбор после основного теста. Сам выпуск PA-1 не меняет."""
from statistics import median

from research.price_action import compare, interval, outcome, totals
from trend_models.price_action import candles, features


def after_fractal(report, sample):
    """В обеих группах ждём вторую правую свечу. До неё исход не измеряем."""
    later, calendar = [], set()
    for symbol, raw in report["results"].items():
        rows = candles(raw)
        calendar.update(x.time for x in rows if x.time >= report["start"])
        for r in sample:
            if symbol != r["symbol"] or not r["fractal"]:
                continue
            t = r["index"]
            note = features(rows, t)
            if not note or note["pa"] != r["pa"] or rows[t+1].time != r["checked"]:
                raise ValueError("Нарушена привязка предупреждения к фракталу")
            regular, _ = outcome(rows, t+1, note)
            equal, _ = outcome(rows, t+1, note, symmetric=True)
            if regular != "pending":
                later.append(dict(date=r["checked"], pa=r["pa"], result=regular, equal=equal))
    return dict(groups=[compare("После фрактала", later), compare("Равные расстояния", later, "equal")],
                interval=interval(later, sorted(calendar)))


def breakdown(report):
    sample = [r for r in report["observations"] if r["selected"] and r["deadline"]]
    groups = []
    for flag in (True, False):
        rows = [r for r in sample if r["simple"] == flag]
        label = "С выходом за край" if flag else "Без выхода за край"
        groups.append(dict(regular=compare(label, rows), equal=compare(label, rows, "equal")))
    distance = [round(median(abs(r["extreme"]-r["close"])/abs(r["target"]-r["close"])
                             for r in sample if r["pa"] == flag), 3) for flag in (True, False)]
    bins = []
    # В долях диапазона перед экстремумом. Границы общие для предупреждений и контроля.
    for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, float("inf"))):
        subset = [r for r in sample if lo <= abs(r["extreme"]-r["close"])/abs(r["target"]-r["close"]) < hi]
        bins.append(compare(f"{lo}–{hi}" if lo < 2 else "от 2", subset))
    both = [r for r in bins if r["yes"]["n"] and r["no"]["n"]]
    weight = sum(r["yes"]["n"]+r["no"]["n"] for r in both)
    adjusted = sum((r["yes"]["hit"]/r["yes"]["n"] - r["no"]["hit"]/r["no"]["n"])
                   * (r["yes"]["n"]+r["no"]["n"]) for r in both)
    early = [r for r in sample if not r["simple"]]
    parts = [compare("2017–2021", [r for r in early if r["date"] < "2022"], "equal"),
             compare("2022–2026", [r for r in early if r["date"] >= "2022"], "equal")]
    parts.extend(compare(s, [r for r in early if r["symbol"] == s], "equal") for s in sorted(report["results"]))
    return dict(groups=groups, distance=distance, bins=bins, weight=weight, parts=parts,
                later=after_fractal(report, sample),
                adjusted=round(100*adjusted/weight, 2) if weight else None,
                simple_equal=compare("Простой выход", sample, "equal", "simple"),
                halt=totals([r for r in sample if r["e"] <= "2022-02-25" and r["deadline"] >= "2022-03-24"],
                            "result"))


if __name__ == "__main__":
    import argparse
    import json
    from market_data.snapshots import digest
    from research.m1 import save
    from research.price_action import HOME
    from web.routers.price_action import load, render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    data, key = load(HOME)
    if parser.parse_args().offline:
        html = render(data, offline=True)
        folder = HOME/key/digest(html)
        folder.mkdir(exist_ok=True)
        save(folder/"index.html", html.encode("utf8"))
        print(folder/"index.html")
    else:
        print(json.dumps(breakdown(data), ensure_ascii=False, indent=2))
