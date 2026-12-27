"""Сравнение ранжирования, дополнительного отбора и восстановления связей на 48 срезах."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analysis.versions import current_versions
from analysis.wave_chain import prior_chains
from research.stage3_controls import CONTROLS, ORDER
from research.stage3_review import DATES, SYMBOLS, digest, inputs, perturb, preserve, read_verified, result_hash
from web.wave_review import review_links
from web.wave_trials import EXTRA_LIMIT, POLICY, build_case, render


def run(job, *, remainder=False):
    source, dest, series, symbol, day, repeat = job
    history, prefix, data, receipt, meta = read_verified(source, symbol, day)
    if repeat:
        changed = perturb(history, day)
        retry, _, stamp = inputs(changed, symbol, day, meta["code"])
        if not retry.equals(prefix) or stamp != data["extra"]["stamp"]:
            raise ValueError("Изменились доступные данные")
        prefix = retry
    counts, found = data["counts"], data["found"]
    case = build_case(prefix, counts, found, data["extra"]["report"], symbol=symbol,
                      day=day, key=receipt["key"], series=series,
                      extra_limit=len(found) if remainder else EXTRA_LIMIT)
    # Сравниваем с реальной логикой графика, без обрезки видимым окном.
    current = prior_chains(counts, found, history=prefix, symbol=symbol, timeframe="D")
    baseline = review_links(counts, current, prefix)
    for chain, paths in zip(baseline, case["chains"], strict=True):
        prev = paths["original"]
        if bool(chain.stop) != bool(prev["breaks"]) or len(chain) != len(prev["links"]):
            raise ValueError(f"Изменилась цепочка {symbol} {day}")
        for c, n in zip(chain, prev["links"]):
            item = case["links"][n]
            if [q["idx"] for q in c.points] != [q["i"] for q in item["points"]]:
                raise ValueError("Не совпали исходные точки")
    if result_hash(data) != receipt["cached"]:
        raise ValueError("Обнаружено изменение исходного расчёта")
    case["baseline"] = receipt["cached"]
    case["source"] = meta["markets"][symbol]["sha256"]
    case["bad"] = [d for d in meta["markets"][symbol]["bad"] if d <= day]
    case["rebuilt"] = [d for d in meta["markets"][symbol]["other_sources"] if d <= day]
    path = dest / "cases" / f"{symbol}_{day}.json"
    if remainder:
        raw = path.read_bytes()
        n = len(json.loads(raw)["extra"])
        limited = {**case, "extra": case["extra"][:n]}
        if len(case["extra"]) != case["available"] or digest(limited) != hashlib.sha256(raw).hexdigest():
            raise ValueError("Изменился исходный набор при проверке остатка")
        return case["extra"][n:]
    if repeat and not path.exists():
        raise ValueError("Нет первого результата для сверки")
    preserve(path, case)
    return f"{symbol}_{day}", digest(case)


def series_jobs(source, dest, repeat):
    for series, root, dates in (("base", source, DATES), ("control", dest / "controls", CONTROLS)):
        for symbol in ORDER:
            for day in dates:
                yield root, dest, series, symbol, day, repeat


def check_remainder(job):
    """Проверка лимита только в локальном отчёте. Другие границы не рассматриваются."""
    source, dest, series, symbol, day, _ = job
    key = f"{symbol}_{day}"
    first = run(job, remainder=True)
    second = run((source, dest, series, symbol, day, True), remainder=True)
    if digest(first) != digest(second):
        raise ValueError(f"Повтор изменил остаток {key}")
    return key, first


def assemble(dest, *, audit_source=None, workers=1):
    proof = json.loads((dest / "proof.json").read_bytes())
    cases = []
    for sym in SYMBOLS:
        for d in sorted(DATES + CONTROLS):
            ident = f"{sym}_{d}"
            # Сверяем исходные байты. При декодировании JSON числовые ключи звеньев
            # становятся строками, и порядок повторной сортировки изменяется.
            raw = (dest / "cases" / (ident + ".json")).read_bytes()
            entry = json.loads(raw)
            if (entry["policy"] != POLICY or hashlib.sha256(raw).hexdigest() != proof["hashes"][ident]
                    or entry["day"] != d or entry["symbol"] != sym or not proof["repeat"]
                    or entry["series"] != ("base" if d in DATES else "control")
                    or proof["policy"] != POLICY or proof["versions"] != current_versions()):
                raise ValueError("Нельзя объединять несовместимые версии")
            cases.append(entry)
    if audit_source is not None:
        remaining = {f"{c['symbol']}_{c['day']}" for c in cases if c["available"] > len(c["extra"])}
        jobs = [j for j in series_jobs(audit_source, dest, False) if f"{j[3]}_{j[4]}" in remaining]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            extra = dict(pool.map(check_remainder, jobs))
        if set(extra) != remaining:
            raise ValueError("Отсутствует проверка части остатка")
        preserve(dest / "remainder.json", {"proof": digest(proof), "extra": extra})
        print("Проверено за лимитом", sum(map(len, extra.values())), digest(extra), flush=True)
        for entry in cases:
            entry["remainder"] = extra.get(f"{entry['symbol']}_{entry['day']}", [])
    (dest / "index.html").write_text(render(cases, proof["versions"]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--calculate-only", action="store_true")
    parser.add_argument("--audit-remainder", action="store_true", help="При сборке проверить все варианты на выбранных границах")
    args = parser.parse_args()
    if args.calculate_only and args.audit_remainder:
        parser.error("Остаток проверяется при сборке страницы")
    if not args.render_only:
        (args.dest / "cases").mkdir(exist_ok=True)
        meta = json.loads((args.source / "manifest.json").read_bytes())
        series = json.loads((args.dest / "controls" / "series.json").read_bytes())
        if series != {"source": digest(meta), "dates": list(CONTROLS)}:
            raise ValueError("Разные исходные снимки или даты контроля")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            hashes = dict(pool.map(run, series_jobs(args.source, args.dest, False)))
            print("Рассчитано", len(hashes), flush=True)
            repeated = dict(pool.map(run, series_jobs(args.source, args.dest, True)))
        if repeated != hashes:
            raise ValueError("Повтор изменил результат")
        preserve(args.dest / "proof.json", {"hashes": hashes, "repeat": True, "versions": meta["versions"],
                                            "source": digest(meta), "policy": POLICY})
        print("Повтор подтверждён", len(hashes), digest(hashes), flush=True)
    if not args.calculate_only:
        assemble(args.dest, audit_source=args.source if args.audit_remainder else None, workers=args.workers)


if __name__ == "__main__":
    main()
