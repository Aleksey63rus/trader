"""Снимок H1. Историческая, известная к началу месяца тридцатка IMOEX."""
from collections import Counter,defaultdict
from datetime import date
from decimal import Decimal as D
import json
import sys
import zlib

from market_data import continuity
from market_data.m5_iss import Archive, candles, valid, THROUGH
from market_data.sources import rows
from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.short_plan import NAMES, SOURCE, source
from trend_models.horizon import measure, rank, regime, strength
from trend_models.price_action import Candle

VERSION = "horizon-1"
HOME = ROOT/"data/research/horizon_20261229"
DOC = ROOT/"docs/HORIZON_PROTOCOL.md"
PROTOCOL = "74af02c7f80a778b450ac95b9b23c8b45a7292516f521e5828d9fa08debdfa6d"
ROUTE = "statistics/engines/stock/markets/index/analytics/IMOEX.json"
START = "2017-02-01"
PANEL = HOME/"panel.json.z"


def protocol():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Проверьте версию протокола H1")


def membership(archive,day):
    actual = []
    while True:
        data = archive.get(ROUTE,date=day,start=len(actual))
        cursor, = rows(data,"analytics.cursor")
        batch = rows(data,"analytics")
        if not batch or cursor["INDEX"]!=len(actual):
            raise ValueError("Неполная выдача по составу "+day)
        for r in batch:
            if (r["indexid"]!="IMOEX" or r["tradedate"]!=day or not r["ticker"]
                    or r["tradingsession"]!=3 or r["weight"]<0):
                raise ValueError("Не совпал состав индекса "+day)
        actual.extend(batch)
        if len(actual)>=cursor["TOTAL"]:
            break
    if len(actual)!=cursor["TOTAL"] or len({x["ticker"] for x in actual})!=len(actual) or len(actual)<30:
        raise ValueError("Неоднозначный состав "+day)
    ranked = sorted(actual,key=lambda x:(-x["weight"],x["ticker"]))
    return dict(date=day,total=len(actual),weights={x["ticker"]:x["weight"] for x in ranked[:30]})


def monthly(archive,dates):
    ends = {d[:7]:d for d in dates if "2017-01"<=d[:7]<="2026-11"}
    months = sorted({d[:7] for d in dates if START<=d<=THROUGH})
    result = {}
    for month in months:
        prior = max(d for d in ends.values() if d[:7]<month)
        result[month] = membership(archive,prior)
    return result


def collect(archive,symbol):
    raw = candles(archive.get,symbol,24,"2015-01-01",THROUGH)
    result = {}
    for stamp,r in raw.items():
        day = stamp[:10]
        if day in result or date.fromisoformat(day).isoformat()!=day or (result and day<=last):
            raise ValueError("Повтор или обратный порядок "+symbol)
        last = day
        result[day] = [r[k] for k in ("open","high","low","close","volume","value")] if valid(r) else None
    return result


def observe(symbol,daily,dates,months,benchmark,splits,panel):
    stats = Counter()
    bars,volume,values = [],[],[]
    segments = {}
    transitions = []
    origin = None
    for i,day in enumerate(dates):
        q = daily.get(day)
        enrolled = symbol in months.get(day[:7],{}).get("weights",{})
        if enrolled:
            stats["member"] += 1
        if not q:
            if enrolled:
                stats["missing"] += 1
            bars,volume,values = [],[],[]
            continue
        bar = Candle(day,*(D(str(v)) for v in q[:4]))
        if bars and (any(bars[-1].time<x<=day for x in splits)
                     or abs(bar.open/bars[-1].close-1)>D(".35")):
            transitions.append(day)
            bars,volume,values = [],[],[]
        if not bars:
            origin = day
        segments[day]=origin
        bars.append(bar)
        volume.append(D(str(q[4])))
        values.append(D(str(q[5])))
        if not enrolled and (symbol not in NAMES or day<"2017-01-31"):
            continue
        item = measure(bars,volume,values,len(bars)-1)
        if item is None:
            if enrolled:
                stats["warmup" if len(bars)<61 else "thin"]+=1
            continue
        if enrolled:
            stats["eligible"]+=1
        item["member"] = enrolled
        item["score"] = None
        if enrolled and len(bars)>=121:
            item["score"]=strength([x.close for x in bars[-121:]],benchmark[i-120:i+1])
        panel[day][symbol]=item
    summary = dict(symbol=symbol,first=min(daily,default=None),last=max(daily,default=None),
                   rows=len(daily),bad=sum(x is None for x in daily.values()),splits=sorted(splits),
                   breaks=transitions,**{k:stats[k] for k in ("member","missing","warmup","thin","eligible")})
    if summary["member"]!=sum(summary[k] for k in ("missing","warmup","thin","eligible")):
        raise ArithmeticError(symbol)
    return summary,segments


def make(offline=True):
    protocol()
    archive = Archive(HOME/"iss",offline=offline)
    raw,dates,payments,extra,_ = source()
    if dates!=sorted(set(dates)) or dates[-1]>"2026-12-26":
        raise ValueError("Календарь изменился")
    months = monthly(archive,dates)
    symbols = sorted({s for x in months.values() for s in x["weights"]}|set(NAMES))
    split_key = continuity.splits()["proof"]
    changes = json.loads((continuity.HOME/"splits.json").read_bytes())["splits"]["data"]
    benchmark = [extra["context"]["index"].get(day) for day in dates]
    panel,info,series,segments = defaultdict(dict),[],{},{}
    for s in symbols:
        daily = collect(archive,s)
        if s in NAMES:
            for x in raw[s]:
                day = x["date"]
                if x["valid"] and (not daily.get(day) or any(abs(daily[day][j]-x[k])>1e-6
                      for j,k in enumerate(("open","high","low","close","volume")))):
                    raise ValueError("Изменились цены или объём снимка М5 "+s+" "+day)
        splits = {d for d,symbol,_,_ in changes if symbol==s and "2015-01-01"<=d<=THROUGH}
        summary,seg = observe(s,daily,dates,months,benchmark,splits,panel)
        series[s],segments[s]=daily,seg
        info.append(summary)
        print(s,len(daily),summary["member"],summary["eligible"],summary["missing"],flush=True)
    for i,d in enumerate(dates):
        observations = panel.get(d,{})
        scores = {s:x["score"] for s,x in observations.items() if x["score"] is not None}
        for s,values in rank(scores,regime(benchmark[max(0,i-19):i+1])).items():
            observations[s].update(values)
    proof = digest([x["proof"] for x in archive.requests])
    return dict(version=VERSION,protocol=PROTOCOL,source=SOURCE,proof=proof,splits=split_key,dates=dates,
        benchmark=benchmark,months=months,series=series,segments=segments,info=info,panel=panel,
        ex={s:sorted(x["ex"] for x in payments if x["symbol"]==s) for s in NAMES})


def load():
    protocol()
    record = json.loads(zlib.decompress(PANEL.read_bytes()))
    data = record["data"]
    if record["key"]!=digest(data) or data["protocol"]!=PROTOCOL or data["source"]!=SOURCE:
        raise ValueError("Неверная панель")
    return data,record["key"]


if __name__=="__main__":
    data = make("--download" not in sys.argv)
    key = digest(data)
    packet = encode(dict(key=key,data=data))
    if "--verify" not in sys.argv:
        save(PANEL,zlib.compress(packet,level=3))
    if zlib.decompress(PANEL.read_bytes())!=packet:
        raise ValueError("Не совпала матрица")
    print("OK",key,len(data["months"]),len(data["info"]),len(data["dates"]))
