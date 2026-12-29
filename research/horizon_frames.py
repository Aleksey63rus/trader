"""Преобразование проверенного часового снимка в доступные отметки времени."""
from collections import defaultdict
from datetime import timedelta
import pandas as pd

from analysis.market_periods import aggregate_hours
from market_data.moex_hours import hours
from market_data.snapshots import digest
from research import pa_hours, pa_intraday_check
from research.pa_moex import HOURS
from trend_models.horizon import half,trigger
from trend_models.price_action import candles


def timeline(frame,main):
    output = defaultdict(dict)
    keys = ["open","high","low","close"]
    series = {x.time:x for x in candles(frame[keys].itertuples(name=None))}
    for size in (2,4,8):
        total = aggregate_hours(frame,size,cutoff=pd.Timestamp("2026-12-27"))
        if total.bad_source_bars.any():
            raise ValueError("Нарушена исходная свеча")
        full = total.loc[~total.shortened]
        current = candles(full[keys].itertuples(name=None))
        for bar,known in zip(current,full.confirmed_at,strict=True):
            d = bar.time[:10]
            if str(known)[:10]>d:
                continue
            if size!=2:
                output[d][str(size)] = dict(side=half(bar),start=bar.time[11:16],end=str(known)[11:16])
                continue
            if d not in main or bar.time[11:16]<"10:00":
                continue
            session = hours(d,primary=True)
            ready = known+timedelta(hours=1)
            one = series.get(str(known))
            if (not one or str(ready)[:10]!=d or not session.contains(bar.time[11:16]) or
                    not session.contains(ready.strftime("%H:%M"))):
                continue
            side = half(bar)
            if side and trigger(bar,one,side):
                output[d].setdefault(str(side),dict(start=bar.time[11:16],two=str(known)[11:16],
                    last=(ready-timedelta(minutes=1)).strftime("%H:%M"),ready=ready.strftime("%H:%M")))
    return output


def prepare(inputs):
    src = pa_hours.prepare(inputs)
    if src["key"]!=HOURS:
        raise ValueError("Исходные часы изменились")
    patch = pa_intraday_check.repair(src,inputs)
    result = {}
    for symbol,values in src["data"]["symbols"].items():
        df = pd.DataFrame(values["rows"],columns=["ts",*pa_hours.COLS])
        df["ts"] = pd.to_datetime(df["ts"])
        result[symbol] = timeline(df.set_index("ts"),set(inputs[1]))
    return result,digest([HOURS,patch,result])
