"""Сбор постоянной локальной ведомости и интерактивного досье. Без обращения к бирже."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from analysis.count_engine import _ends_at_swing
from analysis.impulse_te import rank_counts
from analysis.labels_ru import GUIDELINE, pattern_ru, direction_ru
from analysis.models import WaveCount
from analysis.search_explain import _rule_label
from analysis.search_trace import rank_id
from analysis.swing_detector import find_swings
from analysis.wave_chain import BLOCKED
from config import ATR_MULTIPLIER, ATR_PERIOD, LOOKBACK
from research.stage3_links import confirm, date_of, geometry, inspect_copy
from research.stage3_review import DATES, SYMBOLS, digest, encode, inputs, load_input, preserve, read_verified

# Только метки для поиска контрольных случаев в уже полученной выдаче.
SEGMENTS = {("2026-06-03", "2026-07-20"): "снижение", ("2026-07-20", "2026-11-13"): "рост"}
LABELS = {
    "truncation_only_after_w5": "Усечение оценивается только после волны 5",
    "parent_role": "Положение диагонали в старшей волне допустимо",
    "leading_internal_sequence": "Волны 1, 3 и 5 образуют допустимую последовательность",
    "w5_may_truncate": "Для волны 5 допускается усечение",
    "a_internal": "Проверено внутреннее строение A",
    "b_internal": "Проверено внутреннее строение B",
    "c_internal": "Проверено внутреннее строение C",
    "w_is_zigzag": "W имеет форму зигзага",
    "x_is_correction": "X является коррекцией",
    "y_is_zigzag": "Y имеет форму зигзага",
    "triangle_bounds": "Соблюдены границы треугольника",
    "triangle_internal": "Проверено внутреннее строение треугольника",
    "c_not_beyond_a": "C не выходит за A",
    "d_not_beyond_b": "D не выходит за B",
    "e_not_beyond_c": "E не выходит за C",
    "d_horizontal_b": "D находится на уровне B",
    "b_breaks_a_start": "B проходит начало A",
    "b_retraces_ninety": "Проверен порог отката B в 90 процентов",
    "c_holds_before_a_end": "C не доходит до конца A",
    "c_near_a_end": "Конец C находится вблизи конца A",
}


def excluded(item):
    if item.pattern in BLOCKED:
        return "unsupported_pattern"
    if item.overlap_exception:
        return "overlap_exception"
    if item.status not in ("complete", "developing"):
        return "other_status"
    return ""


def queue_map(ranked, report):
    """Воспроизводим принадлежность к очереди и сверяем с фактической трассой."""
    actual = {item["position"]: key for key, item in report["rank_preliminary"].items()}
    live = [(i, c) for i, c in enumerate(ranked, 1) if not excluded(c)]
    queues = {}

    def take(items, n, label):
        for i, c in items:
            if not n:
                break
            if i in queues:
                continue
            if actual.get(i) != rank_id(c):
                raise ValueError(f"Не удалось восстановить очередь {label}, позиция {i}")
            queues[i] = label
            n -= 1
        if n:
            raise ValueError("Очередь короче отчёта")

    take(live, report["inspected"], "основная")
    recent = ((i, c) for i, c in live if report["latest_swing"] and _ends_at_swing(c, report["latest_swing"]))
    take(recent, report["recent_inspected"], "последняя точка")
    completed = ((i, c) for swing in report["completed_swings"] for i, c in live
                 if c.pattern == "impulse" and c.status == "complete" and _ends_at_swing(c, swing))
    take(completed, report["completed_inspected"], "недавний импульс")
    if (set(queues) != set(actual) or len(live) != report["eligible_count"]
            or len(live) - len(queues) != report["unchecked_count"]
            or len(queues) != len(report["accepted_before_context"]) + len(report["rejected_checked"])):
        raise ValueError("Нарушен баланс очередей")
    return queues


def audit_points(points, prefix):
    rows = []
    for q in points:
        rows.append({"date": date_of(q), "price": q["price"], "kind": q["kind"],
                     "confirm": confirm(q, prefix), "idx": q["idx"]})
    return rows


def prove_first(points, frame):
    # Используем сам детектор, включая фильтр ATR, до и на свече подтверждения.
    def visible(size, idx, kind):
        swings = find_swings(frame.iloc[:size], lookback=LOOKBACK, atr_period=ATR_PERIOD,
                             atr_multiplier=ATR_MULTIPLIER)
        return any(s.idx == idx and s.kind == kind and s.confirmed_idx == idx + LOOKBACK for s in swings)
    for i, kind in sorted(points):
        j = i + LOOKBACK
        if visible(j, i, kind) or not visible(j + 1, i, kind):
            raise ValueError(f"Не воспроизведено подтверждение {i} {kind}")


def describe(model, prefix, number, **more):
    points = audit_points(model.points, prefix)
    return {"id": number, "pattern": model.pattern, "direction": model.direction,
            "name": pattern_ru(model.pattern) + " " + direction_ru(model.direction),
            "status": model.status, "points": points, "verdict": model.checklist_verdict,
            "structure": model.structure_confirmed, "tail": len(prefix) - 1 - points[-1]["idx"],
            "check": model.checklist_items, "rules": model.rule_results,
            "hints": model.guidelines_hit, **more}


def summarise_early(report):
    groups = []
    for group, name in [("impulse", ""), ("corrections", "correction_"), ("diagonal", "diagonal_")]:
        attempts = refusals = 0
        for model, data in report["primary_" + group].items():
            absent = sum(data["no_model"].values())
            attempts += data["attempts"]
            refusals += absent + data["invalid"]
            reasons = []
            for kind, field in [("none", "no_model"), ("invalid", "invalid_reasons"), ("rule", "fail_rules")]:
                for key, n in data[field].items():
                    points = data["examples"].get(kind + ":" + key) or []
                    reasons.append([_rule_label(key) if kind == "rule" else key, n, [date_of(p) for p in points]])
            title = "Расширенная или бегущая плоскость" if model == "flat" else pattern_ru(model)
            groups.append({"model": title, "attempts": data["attempts"], "absent": absent,
                           "invalid": data["invalid"], "reasons": sorted(reasons, key=lambda a: -a[1])})
        if (attempts != report[name + "candidates_checked"] or refusals != report[name + "candidates_rejected"]):
            raise ValueError("Нарушен баланс первичного отсева")
    return groups


def catalogue(path, ranked, report, prefix, structure, shown, symbol):
    queues = queue_map(ranked, report)
    numbers = {key: v["position"] for key, v in report["rank_preliminary"].items()}
    snapshots = (WaveCount(**d) for d in report["accepted_before_context"])
    accepted = {numbers[rank_id(c)]: c for c in snapshots}
    rejected = {numbers[rank_id(SimpleNamespace(**d))]: d for d in report["rejected_checked"]}
    final = {numbers[rank_id(c)]: c for c in shown}
    if (set(accepted) & set(rejected) or set(accepted) | set(rejected) != set(queues)
            or not set(final) <= set(accepted)):
        raise ValueError("Не совпали модели на этапах отбора")

    steps = []
    for phase in ("rank_shortlist_steps", "rank_final_steps"):
        for step in report[phase]:
            steps.append([step["stage"], [numbers[k] for k in step["order"]]])
    if steps[-1][1] != list(final):
        raise ValueError("Не совпал порядок показа")
    inspected, missed, failed = [], [], []
    samples, exclusions = set(), Counter()

    def segment(c):
        return SEGMENTS.get((date_of(c.points[0]), date_of(c.points[-1])), "") if symbol == "SBER" else ""

    for n in [*final, *[i for i in accepted if i not in final]]:
        c = final.get(n, accepted[n])
        key = rank_id(c)
        factors = [report["rank_preliminary"][key]["factors"], report["rank_shortlist_factors"][key],
                   report["rank_final_factors"].get(key)]
        inspected.append(describe(c, prefix, n, queue=queues[n], factors=factors, segment=segment(c)))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["место", "тип", "направление", "индексы D от 0", "этап", "очередь", "контроль SBER"])
        for i, item in enumerate(ranked, 1):
            gate = excluded(item)
            # В полном журнале достаточно индексов. Даты обращаются к зафиксированному ряду.
            label = segment(item) if symbol == "SBER" else ""
            if gate:
                exclusions[gate] += 1
            elif i in accepted:
                gate = "показан" if i in final else "допущен до контекста"
            elif i in rejected:
                gate = "отказ при проверке"
                copy = inspect_copy(item, structure)
                if copy.status != "invalid" and copy.checklist_verdict != "fail":
                    raise ValueError("Не воспроизведён отказ")
                failed.append(describe(copy, prefix, i, queue=queues[i], segment=label))
            else:
                gate = "не проверен"
                if item.pattern not in samples or label:
                    samples.add(item.pattern)
                    copy = inspect_copy(item, structure)
                    missed.append(describe(copy, prefix, i, segment=label))
            writer.writerow([i, item.pattern, item.direction, " ".join(str(q["idx"]) for q in item.points),
                             gate, queues.get(i, ""), label])
    if Counter(report["precheck_excluded"]) != exclusions:
        raise ValueError("Не совпал предварительный отсев")
    return {"accepted": inspected, "shown": list(final), "missed": missed, "failed": failed, "steps": steps}


def build_case(job):
    folder, symbol, day = job
    ident = f"{symbol}_{day}"
    _, prefix, result, receipt, meta = read_verified(folder, symbol, day)
    proof = json.loads((folder / "links" / (ident + ".json")).read_bytes())
    chain = proof["trace"]
    if proof["audit"] != receipt or proof["repeat_sha256"] != digest(chain):
        raise ValueError("Не подтверждена версия цепочки")
    stamp, r = result["extra"]["stamp"], result["extra"]["report"]
    if r["htf_bars"] != stamp["weekly"]:
        raise ValueError("Не совпала граница недель")
    coarse, structure = geometry(prefix)
    raw = result["found"]
    ranked = rank_counts(raw, last_price=float(prefix.close.iloc[-1]), mode=r["rank_mode"])
    path = folder / "cases"
    path.mkdir(exist_ok=True)
    cards = catalogue(path / (ident + ".csv"), ranked, r, prefix, structure, result["counts"], symbol)
    pool = {"stamp": stamp, "receipt": receipt, "before_context": r["accepted_before_context"],
            "trace": {k: v for k, v in r.items() if k.startswith("rank_")},
            "published": [c.to_dict() for c in result["counts"]], "rejected": r["rejected_checked"]}
    preserve(path / (ident + "_pool.json"), pool)
    links = [describe(inspect_copy(WaveCount(**c), structure), prefix, -i)
             for i, c in enumerate(chain["links"], 1)]
    levels = ("inspected", "recent_inspected", "completed_inspected", "eligible_count", "unchecked_count",
              "precheck_excluded", "max_search_swings", "max_skip_pivots", "inspect_cap", "recent_unchecked_count",
              "completed_unchecked_count", "swing_window_hit", "skip_limit_hit", "htf_structure_confirmed")
    swings = [{"date": str(prefix.index[p.idx].date()), "idx": p.idx, "kind": p.kind, "price": float(p.price),
               "confirm": str(prefix.index[p.confirmed_idx].date())} for p in coarse[-r["max_search_swings"]:]]
    points = {(q["idx"], q["kind"]) for q in swings}
    for card in cards["accepted"] + cards["missed"] + cards["failed"] + links:
        points.update((q["idx"], q["kind"]) for q in card["points"])
    prove_first(points, structure[1])
    info = meta["markets"][symbol]
    early = summarise_early(r)
    case = {"stamp": stamp, "proof": receipt, "chain_proof": proof["repeat_sha256"],
            "pool_sha256": digest(pool), "first_tests": len(points),
            "weekends": int((prefix.index.day_of_week >= 5).sum()),
            "bad": [d for d in info["bad"] if d <= day], "rebuilt": [d for d in info["other_sources"] if d <= day],
            "chain": {**chain, "links": links}, "swings": swings, "found": len(raw),
            "report": {k: r[k] for k in levels}, "early": early, **cards}
    preserve(path / (ident + ".json"), case)
    return symbol, day, len(cards["accepted"]), len(cards["missed"]), len(cards["failed"])


def render(folder):
    markets, cases, labels = {}, {}, {}
    for symbol in SYMBOLS:
        history, meta = load_input(folder, symbol)
        markets[symbol] = [[str(t.date()), *values] for t, *values in history.itertuples(name=None)]
        for day in DATES:
            key = f"{symbol}_{day}"
            path = folder / "cases"
            c = json.loads((path / f"{key}.json").read_bytes())
            pool = json.loads((path / f"{key}_pool.json").read_bytes())
            stamp = c["stamp"]
            _, _, expected = inputs(history, symbol, day, meta["code"])
            if (stamp != expected or digest(pool) != c["pool_sha256"] or pool["receipt"] != c["proof"]
                    or stamp != pool["stamp"] or digest(stamp) != c["proof"]["key"]
                    or stamp["day"] != day or stamp["symbol"] != symbol or stamp["code"] != meta["code"]
                    or c["proof"]["cached"] != c["proof"]["repeated"]):
                raise ValueError(f"Несовместимые версии {key}")
            for model in c["accepted"] + c["missed"] + c["failed"] + c["chain"]["links"]:
                for rule in model["rules"]:
                    labels[rule["rule"]] = LABELS.get(rule["rule"]) or _rule_label(rule["rule"])
            cases[key] = c
    payload = {"cases": cases, "markets": markets, "rules": labels, "hints": GUIDELINE,
               "days": DATES, "symbols": SYMBOLS, "versions": meta["versions"]}
    template = Path(__file__).with_name("stage3_review.html").read_text(encoding="utf-8")
    page = template.replace("__REVIEW_DATA__", encode(payload).decode("utf-8").replace("<", "\\u003c"))
    (folder / "index.html").write_text(page, encoding="utf-8")
    print("Досье", folder / "index.html", len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        jobs = [(args.folder, s, d) for s in ("GAZP", "IMOEX2", "SBER") for d in DATES]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(build_case, jobs):
                print(*row, flush=True)
    render(args.folder)


if __name__ == "__main__":
    main()
