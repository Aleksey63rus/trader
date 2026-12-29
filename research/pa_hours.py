"""Проверка ряда 1H на изученных датах. Восстановление из локальных минут."""
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import json
import zlib

import pandas as pd

from analysis.market_periods import aggregate_hours
from market_data.m5_depth import extract, Archive, PREVIOUS
from market_data.snapshots import ROOT, readonly, digest, encode
from research.m1 import save
from research.short_plan import NAMES, SOURCE, source
from trend_models.price_action import candles, features, WARMUP

HOME = ROOT/"data/research/pa_moex_20261229"
FRAMES = (2,4,8)
FIRST, LAST = "2016-01-01", "2026-12-26"
INPUT = HOME/"hours-v1.json.z"
COLS = ("open","high","low","close","volume")


def roll(items):
    return [items[0][1], max(r[2] for r in items), min(r[3] for r in items),
            items[-1][4], sum(r[5] for r in items)]


def matches(group, day):
    return bool(group) and all(abs(v-day[k]) < 1e-7 for k,v in zip(COLS, roll(group),strict=True))


def check_symbol(symbol, days):
    by_day = defaultdict(list)
    issue = extract(Archive(PREVIOUS/"iss", offline=True),symbol)
    minutes = defaultdict(list)
    for t, row in sorted({**issue["check"], **issue["tail"]}.items()):
        if t[:10] <= LAST:
            minutes[t[:10]].append([t, *(row[k] for k in COLS)])
    result, changed, failed, volumes = [], [], [], []
    with closing(readonly(ROOT/"data/markets"/(symbol+".sqlite"))) as db:
        db.execute("BEGIN")
        for r in db.execute("""SELECT ts,open,high,low,close,volume FROM candles WHERE timeframe='1H'
                     AND ts>=? AND ts<'2026-12-22' ORDER BY ts""",(FIRST,)):
            by_day[r[0][:10]].append(list(r))
        if by_day.keys()-days.keys():
            raise ValueError("Лишние торговые даты "+symbol)
        for day, row in sorted(days.items()):
            group = by_day[day]
            if not matches(group,row):
                raw = minutes.get(day) or list(db.execute("""SELECT ts,open,high,low,close,volume
                        FROM candles WHERE timeframe='1M' AND ts>=? AND ts<=? ORDER BY ts""",
                        (day,day+" 23:59:59")))
                candles(r[:5] for r in raw)
                if matches(raw,row) and all(r[5]>0 for r in raw):
                    group = [[h+":00:00", *roll(list(chunk))] for h,chunk in groupby(raw,lambda r:r[0][:13])]
                    changed.append(day)
                elif (group and raw and roll(group)[:4] == roll(raw)[:4] == [row[k] for k in COLS[:4]]):
                    volumes.append(day)
                else:
                    failed.append(day)
                    continue
            candles(r[:5] for r in group)
            if (day not in volumes and not matches(group,row)) or any(r[5]<=0 for r in group):
                raise ValueError("Неверное восстановление "+symbol+day)
            result.extend(group)
    return dict(rows=result, rebuilt=changed, missing=failed, volume_gap=volumes)


def prepare(raw):
    if not INPUT.exists():
        HOME.mkdir(parents=True,exist_ok=True)
        inputs = {s:check_symbol(s,{r["date"]:r for r in raw[0][s] if r["valid"] and r["date"]>=FIRST}) for s in NAMES}
        packet = dict(source=SOURCE, symbols=inputs)
        save(INPUT,zlib.compress(encode(dict(key=digest(packet),data=packet))))
    stored = json.loads(zlib.decompress(INPUT.read_bytes()))
    if digest(stored["data"])!=stored["key"] or stored["data"]["source"]!=SOURCE:
        raise ValueError("Не совпадает источник 1H")
    return stored


def signals(source):
    values, audit = [], []
    for symbol, record in source["data"]["symbols"].items():
        frame = pd.DataFrame(record["rows"],columns=["ts", *COLS])
        frame["ts"] = pd.to_datetime(frame["ts"])
        frame = frame.set_index("ts")
        gaps = record["missing"]
        for size in FRAMES:
            grouped = aggregate_hours(frame,size,cutoff=pd.Timestamp("2026-12-27"))
            if grouped.bad_source_bars.any():
                raise ValueError("Противоречивый OHLC "+symbol)
            bars = candles(grouped[["open","high","low","close"]].itertuples(name=None))
            count = 0
            start = 0
            segment = bars
            for i in range(1,len(bars)):
                if any(bars[i-1].time[:10] < d <= bars[i].time[:10] for d in gaps):
                    start = i
                    segment = bars[start:]
                if i-start <= WARMUP:
                    continue
                if grouped.shortened.iloc[i] or grouped.shortened.iloc[i-1]:
                    continue
                x = features(segment,i-start)
                if not x or not x["pa"]:
                    continue
                ready = str(grouped.confirmed_at.iloc[i])
                if ready[:10]!=bars[i].time[:10]:
                    continue
                values.append(dict(symbol=symbol, size=size, e=bars[i-1].time, bar=bars[i].time,
                                   known=ready, side=x["side"], marks=x["support"]))
                count += 1
            audit.append(dict(symbol=symbol,size=size,source=len(frame),bars=len(bars),
                shortened=int(grouped.shortened.sum()), alerts=count, rebuilt=record["rebuilt"],
                missing=gaps, volume_gap=record["volume_gap"]))
    return values, audit


if __name__ == "__main__":
    data = prepare(source())
    print(data["key"])
    for s,x in data["data"]["symbols"].items():
        print(s,len(x["rows"]),len(x["rebuilt"]),x["missing"])
