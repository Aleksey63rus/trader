"""H11. Воспроизведение полных 4Ч и 8Ч непосредственно из архива H3."""
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import groupby
import sys

import pandas as pd

from analysis.market_periods import aggregate_hours
from market_data.m5_iss import Archive, candles
from market_data.snapshots import digest
from research.exit_data import HOME as H2, inputs
from research.exit_scale import scale
from research.fractal_data import HOME as H3, windows
from research.fractal_hours import checked
from research.fractal_publish import WIDE, load
from research.pa_hours import COLS
from research.rotation_data import segments
from research.structure_data import dataset
from research.transition_config import check, store
from trend_models.transition import asof, weekly


def full(items, size, counts):
    if not items:
        return []
    df = pd.DataFrame(items, columns=["ts", *COLS])
    group = aggregate_hours(df, size, cutoff=pd.Timestamp("2026-12-27"))
    if group.bad_source_bars.any():
        raise ValueError("Испорченный час")
    kept = group.loc[~group.shortened]
    counts["short"+str(size)] += len(group)-len(kept)
    counts["full"+str(size)] += len(kept)
    return list(zip(kept.confirmed_at.dt.strftime("%Y-%m-%d %H:%M"),
                    kept.high, kept.low, strict=True))


def run(verify=False):
    check()
    source = inputs()
    scale(source, Archive(H2/"iss", offline=True))
    bars = dataset()
    if bars["days"] != source["dates"]:
        raise ValueError("Календарь H8")
    archive = Archive(H3/"iss", offline=True)
    data, audit = {}, []
    for s, start, end in windows(source):
        raw = candles(archive.get, s, 60, start, end)
        daily = source["series"][s]
        stream = bars["streams"].get(s, {})
        counts = Counter()
        hourly = []
        seen = set()
        for d, group in groupby(raw.items(), lambda item: item[0][:10]):
            items, issue = checked(group, s, d, daily.get(d))
            if issue:
                counts[issue] += 1
            if d in daily:
                hourly.extend(items)
                seen.add(d)
        counts["hours"] = len(hourly)
        keys = sorted(daily)
        hours = [item[0][:10] for item in hourly]
        data[s] = tape = {}
        for days in segments(stream, bars["days"], source["segments"][s]):
            a, b = days[0], days[-1]
            dates = keys[bisect_left(keys, a):bisect_right(keys, b)]
            week = weekly((d, *daily[d][1:3]) for d in dates)
            for d, (trend, stamp) in zip(days, asof(week, days), strict=True):
                tape[d] = dict(w1=trend, week=stamp)
                if daily[d][:4] != [stream[d][k] for k in ("open","high","low","close")]:
                    raise ValueError("Шкала цен " + s + d)
            # Если за реальный торговый день часов нет, новый разогрев с нуля.
            for present, chunk in groupby(dates, lambda d: d in seen):
                group = list(chunk)
                if not present:
                    counts["missing"] += len(group)
                    continue
                rows = hourly[bisect_left(hours, group[0]):bisect_right(hours, group[-1])]
                main = [d for d in group if d in tape]
                for size in (4, 8):
                    series = full(rows, size, counts)
                    for d, (trend, stamp) in zip(main, asof(series, main), strict=True):
                        tape[d]["h"+str(size)] = trend
                        tape[d]["time"+str(size)] = stamp
            for d in days:
                for size in (4, 8):
                    tape[d].setdefault("h"+str(size), None)
                    tape[d].setdefault("time"+str(size), None)
        audit.append(dict(symbol=s, first=start, last=end, days=len(tape), **counts))
        if len(audit) % 10 == 0:
            print(len(audit), s, flush=True)
    proof = digest(archive.requests)
    if proof != load("wide.z", WIDE)["proof"]:
        raise ValueError("Изменился архив H3")
    print(sum(len(t) for t in data.values()), sum(r["hours"] for r in audit))
    store("frames", dict(proof=proof, audit=audit, data=data), verify)


if __name__ == "__main__":
    run("--verify" in sys.argv)
