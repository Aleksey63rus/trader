"""Сверка E по первичным свечам и восстановленному порядку. Запуск python -m research.verify_stage_e."""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from statistics import median

import pandas as pd

from analysis.history import (HORIZON_BARS as H, ROOT, WARMUP_BARS as W, load_history,
                              quality_report, snapshot_id, snapshot_path)
from analysis.research_e import build_e1, median_distances, summarize
from config import ARCHIVED_E_RULES_VERSION
from research.archive_guard import require_original_rules
from research.replay_stage_e import SOURCE, OUT, expand

RESOLVED = {"target_first", "invalidated", "expired", "ambiguous"}
EXPECTED = {"SBER": [(9, 114), (18, 48), (25, 171), (15, 65), (25, 171), (15, 65)],
            "IMOEX": [(21, 90), (0, 16), (27, 134), (12, 37), (27, 134), (12, 37)]}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(ok, context):
    if not ok:
        raise ValueError(f"Расхождение с архивом E: {context}")


def touch(r):
    return r["current_wave"] == "4" and r["pattern"] in {"impulse", "leading_diagonal", "ending_diagonal"}


def replay_price(r, target, high, low):
    """Независимая проверка исхода без чтения сохранённой метки и без evaluate_episode."""
    i = r["formed_idx"]
    start = min((p["idx"] for p in r.get("points", [])), default=i)
    if not target:
        return "no_target", None, None
    up = r["direction"] == "UP"

    def reached(j):
        if target["kind"] == "cluster":
            return low[j] <= target["high"] and high[j] >= target["low"]
        return high[j] >= target["price"] if up else low[j] <= target["price"]

    if any(reached(j) for j in range(start, i + 1)):
        return "already_reached", None, None
    stop = r.get("invalidation_price")
    for j in range(i+1, min(i+H+1, len(high))):
        hit = reached(j)
        cancelled = False
        if stop is not None:
            diff = low[j]-stop if stop < r["close"] else stop-high[j]
            cancelled = diff < 0 or (diff == 0 and touch(r))
        if hit or cancelled:
            result = "ambiguous" if hit and cancelled else ("target_first" if hit else "invalidated")
            return result, j-i, j
    return ("expired" if i+H < len(high) else "pending"), None, None


def verify(symbol, history, episodes):
    published = read(SOURCE / f"{symbol}_summary.json")
    snapshot = snapshot_id(snapshot_path(symbol)[0], rules_version=ARCHIVED_E_RULES_VERSION)
    n = len(history)-W
    check(published in read(SOURCE/"run.json"), symbol)
    check(published["snapshot"] == snapshot and published["analyzed_bars"] == n, snapshot)
    check(published["quality"] == quality_report(history, symbol), "качество")
    hi, lo = history.high.tolist(), history.low.tolist()
    distances = median_distances(episodes["E3"])
    check(dict(zip(("target","stop"), distances)) == published["e1_distances"], "медианы")
    e1 = build_e1(history, *distances)
    check(len(e1) == len(episodes["E1"]), "E1")
    with (SOURCE / f"{symbol}_episodes.csv").open(encoding="utf8", newline="") as fp:
        exported = list(csv.DictReader(fp))
    check(len(exported) == sum(map(len, episodes.values())), "размер CSV")
    by_key = {(x["experiment"], x["episode_id"]): x for x in exported}
    check(len(by_key) == len(exported), "повторы CSV")
    result = {}
    for mode, rows in sorted(episodes.items()):
        for pos, r in enumerate(rows):
            key = mode, r["episode_id"]
            i = r["formed_idx"]
            check(history.close.iloc[i] == r["close"] and r["horizon_bars"] == H, key)
            check(r["rules_version"] == ARCHIVED_E_RULES_VERSION and r["timeframe"] == "D", key)
            for name, value in by_key.pop(key).items():
                if name == "experiment":
                    continue
                expected = r.get(name)
                check((float(value) == expected if isinstance(expected, (int, float))
                       else value == (expected or "")), (key, name))
            if mode == "E1":
                check(all(e1[pos][k] == r[k] for k in ("episode_id", "observations", "direction",
                          "primary_target", "invalidation_price")), key)
            else:
                check(r["symbol"] == symbol and r["data_snapshot_id"] == snapshot
                      and r["experiment"] == mode and r["settings"] == published["settings"], key)
                for p in r["points"]:
                    check(0 <= p["idx"] <= p["confirmed_idx"] <= i and
                          str(history.index[p["idx"]]) == p["timestamp"], (key, p))
                sign = 1 if r["direction"] == "UP" else -1
                levels = [t for t in r["targets"] if t["kind"] == "level"
                          and sign*(t["price"]-r["close"]) > 0]
                check(min(levels, key=lambda t: abs(t["price"]-r["close"]), default=None)
                      == r["primary_target"], key)
            if r["kind"] == "completed_structure":
                check(r["outcome"] == "completed_structure" and
                      "complete" in (r["status"], r["current_wave_status"]), key)
                continue
            for target, saved in [(r["primary_target"], r), *zip(r["clusters"], r["cluster_outcomes"], strict=True)]:
                check(replay_price(r, target, hi, lo) ==
                      (saved["outcome"], saved["bars_to_event"], saved["event_idx"]), key)
        days = expand(rows, history)[W:]
        missing = sum(not d for d in days)
        counts = Counter(r["outcome"] for r in rows)
        summary = summarize(rows, n, missing)
        check(summary == published["summary"][mode], (symbol, mode, "сводка"))
        resolved = [r for r in rows if r["outcome"] in RESOLVED]
        check((counts["target_first"], len(resolved)) == EXPECTED[symbol][int(mode[1])-1], mode)
        result[mode] = dict(dates=n, missing=missing, episodes=len(rows),
                            repeats=sum(r["observations"]-1 for r in rows),
                            full=sum(r["formed_idx"]+H < len(history) for r in resolved),
                            resolved=len(resolved), outcomes=counts,
                            nonpositive=sum(r["primary_target"]["price"] <= 0 for r in resolved),
                            primary=summary["primary"], alternate=summary["alternate"])
    return result


def event(r):
    if r is None or r["outcome"] not in RESOLVED | {"pending"}:
        return None
    return (r["formed_idx"], r["direction"], r["primary_target"]["price"], r["invalidation_price"], touch(r), H)


def active(r, i):
    # Событие на закрытии уже известно. Будущее за пределами i не влияет на доступность.
    return event(r) if (r and i < r["formed_idx"]+H and
                        (r.get("event_idx") is None or r["event_idx"] > i)) else None


def compare(episodes, dates, left, right):
    a, b = [{r["episode_id"]: r for r in episodes[m]} for m in (left, right)]
    summary = Counter(dates=len(dates))
    sample = []
    distances = []
    weekly = Counter()
    for d in dates:
        i = int(d["idx"])
        x, y = d[left].split(), d[right].split()
        for m, ids, lookup in ((left,x,a), (right,y,b)):
            check(set(ids) == {k for k,r in lookup.items()
                               if r["formed_idx"] <= i < r["formed_idx"]+r["observations"]}, (i, m))
        r, s = a[x[0]] if x else None, b[y[0]] if y else None
        summary["set_changed"] += set(x) != set(y)
        summary["order_changed"] += x != y
        summary["primary_changed"] += x[:1] != y[:1]
        summary["primary_pattern_changed"] += (r and r["pattern"]) != (s and s["pattern"])
        summary["either_no_model"] += not x or not y
        summary["weekly_present"] += int(d["parent"])
        summary["weekly_confirmed"] += int(d["confirmed"])
        if right in {"E5","E6"}:
            weekly.update(d[right+"_weekly"].split())
            for field in ("score_changes","coverage_changes"):
                summary[field] += int(d[right+"_"+field]) > 0
        for name, p, q in (
            ("primary", active(r,i), active(s,i)),
            ("any", {e for k in x if (e:=active(a[k],i))}, {e for k in y if (e:=active(b[k],i))}),
            ("new", {event(a[k]) for k in x if a[k]["formed_idx"] == i and event(a[k])},
                    {event(b[k]) for k in y if b[k]["formed_idx"] == i and event(b[k])})
        ):
            label = ("both" if q else "left") if p else ("right" if q else "neither")
            summary[name+"_"+label] += 1
            if p and q:
                summary[name+"_same"] += p == q
        if active(r,i) and active(s,i):
            distances.append([abs(z[k]-z["close"]) if k == "invalidation_price" else
                              abs(z["primary_target"]["price"]-z["close"])
                              for z in (r,s) for k in ("target","invalidation_price")])
        if x[:1] != y[:1] and len(sample) < 3:
            sample.append(dict(date=d["date"], primary=[x[:1], y[:1]], active=[active(r,i),active(s,i)]))
    common = a.keys() & b.keys()
    summary["initial_role_changed"] = sum(a[k]["role"] != b[k]["role"] for k in common)
    summary["positional_role_differences"] = sum(r["role"] != s["role"] for r,s in zip(a.values(),b.values()))
    summary["common_episodes"] = len(common)
    shared = [{event(r): r["outcome"] for r in rows.values() if r["outcome"] in RESOLVED} for rows in (a,b)]
    paired = shared[0].keys() & shared[1].keys()
    check(all(shared[0][k] == shared[1][k] for k in paired), "одинаковые события")
    dates_both = {k[0] for k in shared[0]} & {k[0] for k in shared[1]}
    return dict(summary=summary, alignment=weekly, examples=sample,
                paired_events=len(paired), paired_hits=sum(shared[0][k] == "target_first" for k in paired),
                both_new_dates=[dict(Counter(v for k,v in mapping.items() if k[0] in dates_both))
                                for mapping in shared],
                median_target_cancel_by_day=[median(values) for values in zip(*distances)])


def markets():
    folder = ROOT / "data/markets"
    manifest = {r["ticker"]: r for r in read(folder/"manifest.json")}
    final = {r["ticker"]: r for r in read(folder/"final_audit.json")}
    result = {}
    for path in sorted(folder.glob("*.sqlite")):
        symbol = path.stem
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as conn:
            meta = dict(conn.execute("SELECT key,value FROM meta"))
            check(meta["ticker"] == symbol, symbol)
            item = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), retrieved=meta["retrieved"],
                        unit="POINT" if symbol in {"IMOEX2","IMOEXF"} else "RUB",
                        status=manifest[symbol]["status"], frames={})
            for tf in ("D", "1H", "2H", "4H"):
                df = pd.read_sql_query("SELECT * FROM candles WHERE timeframe=? ORDER BY ts", conn,
                                       params=[tf], parse_dates=["ts"], index_col="ts")
                start, end = str(df.index[0]), str(df.index[-1])
                stats = final[symbol][tf]
                delta = df.index.to_series().diff()
                gaps = delta[delta > pd.Timedelta(days=5)]
                item["frames"][tf] = dict(bars=len(df), start=start, end=end,
                    manifest_bars=manifest[symbol]["counts"][tf],
                    final_matches=(len(df), start, end) == (stats["n"],stats["from"],stats["to"]),
                    duplicates=int(df.index.duplicated().sum()), weekend=int((df.index.day_of_week >= 5).sum()),
                    zero_volume=int((df.volume <= 0).sum()), volume=float(df.volume.sum()),
                    gaps_over_5d={str(t):str(v) for t,v in gaps.items()},
                    bad_ohlc=quality_report(df,symbol)["bad_ohlc"], sources=df.source.value_counts().to_dict())
        result[symbol] = item
    check(set(result) == set(manifest) and len(result)==23, "список инструментов")
    return result


def main():
    require_original_rules()
    with (OUT/"rankings.csv").open(encoding="utf8") as fp:
        rankings = list(csv.DictReader(fp))
    for file, digest in read(OUT/"inputs.json")["sha256"].items():
        if file.startswith(("research/stage_e/", "data/research/", "docs/STAGE_E_")):
            check(hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == digest, file)
    report = {}
    for symbol in EXPECTED:
        history = load_history(symbol)[0]
        episodes = read(SOURCE/f"{symbol}_episodes.json")
        rows = [r for r in rankings if r["symbol"] == symbol]
        check([r["date"] for r in rows] == [str(t.date()) for t in history.index[W:]], symbol)
        report[symbol] = dict(rankings_sha256=hashlib.sha256((OUT/"rankings.csv").read_bytes()).hexdigest(),
            funnels=verify(symbol, history, episodes),
            pairs={a+"-"+b:compare(episodes, rows, a,b) for a,b in (("E3","E5"),("E4","E6"),("E3","E4"))})
    for name, data in (("checks",report), ("market_inventory",markets())):
        (OUT/f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        print(name, len(data))


if __name__ == "__main__":
    main()
