"""Заранее описанная диагностика PA-1 на зафиксированных дневных рядах."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from statistics import median

import numpy as np
import pandas as pd

from analysis.entry_confirm import confirmed_fractals
from analysis.wavebook.logic import proven
from market_data.snapshots import ROOT, digest, encode
from research.blend_plan import NAMES, PERIODS, SOURCE, inputs
from research.m1 import save, csv_bytes
from research.wave_validation import jobs, read_verified
from trend_models.price_action import VERSION, REVERSALS, NAMES as LABELS, candles, features, patterns, titles

HOME = ROOT / "data/research/price_action_20261229"
PROTOCOL = "35496ed45988e25c6c4181b2a30e9a1b4f9d00b4e15111149e14af2988b781c8"
START, THROUGH = PERIODS["all"]
WINDOW = 20
FILES = {"observations.csv":"Дневные наблюдения", "waves.csv":"Последние опоры guide7",
         "models.csv":"Все появления моделей", "groups.csv":"Сравнения и границы"}


def outcome(rows, t, signal, symmetric=False):
    """Проверка строго после решения. В неполном окне ранние исходы тоже цензурируем."""
    if t + WINDOW >= len(rows):
        return "pending", None
    side, distance, start = signal["side"], signal["atr"], rows[t].close
    target = start + side * distance
    boundary = start - side * distance if symmetric else signal["extreme"]
    for i in range(t+1, t+WINDOW+1):
        x = rows[i]
        hit = x.high >= target if side > 0 else x.low <= target
        adverse = x.low if side > 0 else x.high
        gap = side * (adverse - boundary)
        lost = gap < 0 or (symmetric and not gap)
        if hit or lost:
            return ("ambiguous" if hit and lost else "target_first" if hit else "invalidated"), x.time
    return "expired", rows[t+WINDOW].time


def select(symbol, rows, payouts):
    marks = [patterns(rows, i) for i in range(len(rows))]
    models, records = [], []
    for t, x in enumerate(rows):
        if not START <= x.time <= THROUGH:
            continue
        for m in marks[t]:
            models.append(dict(symbol=symbol, day=x.time, model=m.code, side=m.side,
                               began=rows[m.start].time, soft=m.soft))
        note = features(rows, t, marks)
        if not note:
            continue
        if note["atr"] <= 0:
            raise ValueError("Нулевой диапазон для ориентира")
        records.append((t, note))

    # Ни отбор, ни временной приоритет не зависят от исхода или появления фрактала.
    last = -1
    selected = set()
    for t, _ in records:
        if t > last:
            selected.add(t)
            last = t + WINDOW
    fr = set(confirmed_fractals(pd.DataFrame({"high":[float(x.high) for x in rows],
                                             "low":[float(x.low) for x in rows]})))
    observations = []
    for t, note in records:
        e = t-1
        direction = "high" if note["side"] == -1 else "low"
        price = rows[t].close
        result, day = outcome(rows, t, note)
        equal, when = outcome(rows, t, note, symmetric=True)
        distance = note["side"] * note["atr"]
        observations.append(dict(
            symbol=symbol, e=rows[e].time, date=rows[t].time, index=t, selected=t in selected,
            side=note["side"], close=float(price), extreme=float(note["extreme"]),
            pa=note["pa"], simple=note["simple"], support=note["support"], oppose=note["oppose"],
            wait=note["wait"], on_e=titles(marks[e]), on_t=titles(marks[t]),
            target=float(price+distance), mirror=float(price-distance),
            fractal=(direction, e) in fr if t+1 < len(rows) else None,
            checked=rows[t+1].time if t+1 < len(rows) else None,
            result=result, until=day, equal=equal, equal_until=when,
            deadline=rows[t+WINDOW].time if t+WINDOW < len(rows) else None,
            dividend=any(x.time in payouts for x in rows[e:t+WINDOW+1])))
    return observations, models


def wave_check():
    # Lookup of frozen wave cards is isolated from the seven-stock event study.
    archive = ROOT/"data/research/elliott_final_20261227"
    source = ROOT/"data/research/stage3_acceptance_bounds_20261227"
    result, proofs = [], []
    for symbol in ("SBER", "GAZP"):
        for job in jobs(archive, source, symbol):
            _, prefix, data, receipt, meta = read_verified(*job)
            proofs.append((symbol, job[2], meta["markets"][symbol]["sha256"], receipt["cached"]))
            rows = candles(prefix[["open", "high", "low", "close"]].itertuples(name=None))
            for rank, model in enumerate(data["counts"], 1):
                p = model.points[-1]
                e, confirmed = p["idx"], p["confirmed_idx"]
                side = -1 if p["kind"] == "HIGH" else 1
                price = rows[e].high if side < 0 else rows[e].low
                if (model.symbol != symbol or model.timeframe != "D" or rows[e].time != p["timestamp"]
                        or price != Decimal(str(p["price"])) or not e < confirmed < len(rows)):
                    raise ValueError("Опора не совпадает с закрытыми свечами")
                note = features(rows, e+1)
                match = bool(note and note["side"] == side)
                bar = rows[e].time[:10]
                result.append(dict(symbol=symbol, cutoff=job[2], rank=rank, pattern=model.pattern,
                    complete=model.status == "complete", proven=proven(model), e=bar,
                    side=side, price=float(price), eligible=match,
                    date=rows[e+1].time[:10], confirmed=rows[confirmed].time[:10],
                    lead=confirmed-e-1, pa=bool(match and note["pa"]),
                    marks=note["support"] if match else [], source=receipt["cached"]))
    if len(proofs) != 56:
        raise ValueError("Число срезов guide7 изменилось")
    return result, digest(proofs)


def wave_summary(rows):
    unique = {}
    for r in rows:
        key = (r["symbol"], r["e"], r["side"], r["price"])
        if key in unique and unique[key]["pa"] != r["pa"]:
            raise ValueError("Результат у одной опоры изменился")
        unique[key] = r
    leads = [r["lead"] for r in unique.values() if r["pa"]]
    return dict(mentions=len(rows), anchors=len(unique), eligible=sum(x["eligible"] for x in unique.values()),
                alerts=len(leads), lead=median(leads) if leads else None, proven=sum(x["proven"] for x in rows))


def totals(rows, field):
    stats = Counter(x[field] for x in rows)
    n = len(rows)
    return dict(n=n, hit=stats["target_first"], failed=stats["invalidated"],
                ambiguous=stats["ambiguous"], expired=stats["expired"],
                pct=round(100 * stats["target_first"] / n, 2) if n else None)


def compare(title, rows, field="result", flag="pa"):
    yes, no = [totals([x for x in rows if x[flag] == v], field) for v in (True, False)]
    delta = (round(100*(yes["hit"]/yes["n"]-no["hit"]/no["n"]), 2) if yes["n"] and no["n"] else None)
    return dict(label=title, yes=yes, no=no, delta=delta)


def interval(rows, dates):
    """Один и тот же календарный блок для всех бумаг и двух исходов."""
    index = {d:i//60 for i, d in enumerate(dates)}
    blocks = np.zeros((max(index.values())+1, 2, 3), dtype=int)
    for row in rows:
        block = blocks[index[row["date"]], int(row["pa"])]
        block += (1, row["result"] == "target_first", row["equal"] == "target_first")
    rng = np.random.default_rng(29122026)
    samples = blocks[rng.integers(0, len(blocks), size=(10_000, len(blocks)))].sum(axis=1)
    valid = samples[(samples[:, :, 0] > 0).all(axis=1)]
    if len(valid) < 9500:
        return [None, None]
    rates = valid[:, :, 1:]/valid[:, :, :1]
    return np.quantile(100*(rates[:, 1]-rates[:, 0]), [0.025, 0.975], axis=0).T.round(2).tolist()


def summarize(observations, dates):
    full = [r for r in observations if r["deadline"]]
    primary = [r for r in full if r["selected"]]
    ci = interval(primary, dates)
    groups = [compare("Удержание экстремума", primary),
              compare("Равные расстояния", primary, "equal"),
              compare("Простой выход за край свечи", primary, flag="simple"),
              compare("Все окна с повторами", full),
              compare("Без известных отсечек", [r for r in primary if not r["dividend"]]),
              compare("После максимума", [r for r in primary if r["side"] == -1]),
              compare("После минимума", [r for r in primary if r["side"] == 1])]
    periods = [compare(title, [x for x in primary if PERIODS[key][0] <= x["date"] <= PERIODS[key][1]])
               for key, title in (("A","2017–2021"), ("B","2022–2026"), ("2022","2022"))]
    symbols = [compare(s, [x for x in primary if x["symbol"] == s]) for s in NAMES]
    positive = sum(r["delta"] is not None and r["delta"] > 0 for r in symbols)
    passed = (positive >= 5 and all(c and c[0] > 0 for c in ci)
              and all(r["delta"] is not None and r["delta"] > 0 for r in periods[:2]))
    subgroups = {k:totals([r for r in primary if r["pa"] and k in r["support"]], "result") for k in REVERSALS}
    timing = [r for r in observations if r["fractal"] is not None]
    return dict(groups=groups+periods+symbols, counts_by_pattern=subgroups,
                positive=positive, interval=ci, passed=passed, full=len(full), primary=len(primary),
                signals=sum(r["pa"] for r in timing), fractals=sum(r["fractal"] for r in timing),
                both=sum(r["pa"] and r["fractal"] for r in timing), unresolved=len(observations)-len(timing))


def build():
    protocol = (ROOT/"docs/PRICE_ACTION_PROTOCOL.md").read_text(encoding="utf8")
    if digest(protocol) != PROTOCOL:
        raise ValueError("Изменился протокол проверки PA-1")
    data, check, key = inputs()
    source, _, payments, _, _ = data
    if key != SOURCE or set(source) != set(NAMES) or len(check) != 1638:
        raise ValueError("Не подтверждён архив с проверкой 2022 года")
    records, appearances, prices, calendar, audit = [], [], {}, set(), {}
    for symbol in NAMES:
        days = [r for r in source[symbol] if r["valid"]]
        if any(r["symbol"] != symbol or not r["volume"] or r["volume"] <= 0 or not r["value"]
               or r["value"] <= 0 or "2022-02-25" < r["date"] < "2022-03-24" for r in days):
            raise ValueError("Нарушен ряд акций " + symbol)
        raw = [[r[k] for k in ("date", "open", "high", "low", "close")] for r in days]
        bars = candles(raw)
        if bars[0].time != "2015-01-05" or bars[-1].time != THROUGH:
            raise ValueError("Проверьте границы ряда " + symbol)
        calendar.update(x.time for x in bars if x.time >= START)
        prices[symbol] = raw
        audit[symbol] = dict(bars=len(bars), weekend=sum(d["weekend"] for d in days),
            year2022=sum(x.time.startswith("2022") for x in bars), flat=sum(not x.span for x in bars))
        sample, models = select(symbol, bars, {p["ex"] for p in payments if p["symbol"] == symbol})
        records.extend(sample)
        appearances.extend(models)
    stats = summarize(records, sorted(calendar))
    waves, fingerprint = wave_check()
    summary = dict(all=wave_summary(waves), complete=wave_summary([r for r in waves if r["complete"]]),
                   **{s:wave_summary([r for r in waves if r["symbol"] == s]) for s in ("SBER","GAZP")})
    groups = [dict(label=r["label"], delta=r["delta"], **{k+"_"+f:v for k in ("yes","no")
              for f,v in r[k].items()}) for r in stats["groups"]]
    files = {name:csv_bytes(rows) for name, rows in zip(FILES, (records, waves, appearances, groups), strict=True)}
    report = dict(version=VERSION, through=THROUGH, start=START, admission=False, protocol=PROTOCOL,
        source=key, wave_key=fingerprint, summary=summary, audit=audit, results=prices, names=LABELS,
        observations=records, stats=stats, waves=waves, models=dict(Counter(r["model"] for r in appearances)),
        files={name:hashlib.sha256(content).hexdigest() for name, content in files.items()})
    return report, files


def run(verify=False):
    report, files = build()
    key = digest(report)
    folder = HOME/key
    payload = {"report.json":encode(report), **files}
    if verify:
        if ((HOME/"published").read_text(encoding="ascii").strip() != key
                or any((folder/name).read_bytes() != data for name, data in payload.items())):
            raise ValueError("Результаты не воспроизведены")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        for name, data in payload.items():
            save(folder/name, data)
        save(HOME/"published", key.encode("ascii"))
    print(key, len(report["observations"]), report["summary"])
    print(json.dumps(report["stats"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
