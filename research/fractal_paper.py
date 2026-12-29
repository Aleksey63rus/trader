"""Виртуальные счета. Никакого подключения к брокеру. Источник — первые поступившие снимки М5."""
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from itertools import groupby
import json
import sys
from types import SimpleNamespace
import zlib

from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from market_data import m5_forward as m5
from market_data.snapshots import ROOT, digest, encode, now, readonly
from research import exit_forward as h2, shorts
from research.exit_data import inputs, NAMES
from research.exit_wide import Universe, quote
from research.fractal_signals import Combined, decisions
from research.fractal_study import PROTOCOL, config, frames, save, pa_hours, source, HOURS
from trend_models.fractal_stop import organize

FOLDER = ROOT/"data/journals/m678/fractal_paper"
ACTIVE = "active.json"
MODELS = ("add","even","steps","four","eight","safe8")


def enable(folder=FOLDER):
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/ACTIVE).exists():
        stamp = now()
        prior, recorded = h2.journal()
        after = max([prior["after"], (stamp.date()-timedelta(days=1)).isoformat(),
                     *[r["day"] for r in recorded]])
        plan = dict(version=1,protocol=config()["protocol"],created=stamp.isoformat(),after=after,
                    capital=100000,tariff="investor",models=list(MODELS),h2=digest(prior),m5=prior["m5"])
        save(folder/ACTIVE,encode(dict(plan=plan,proof=digest(plan))))
    return journal(folder)[0]


def journal(folder=FOLDER):
    saved = json.loads((folder/ACTIVE).read_bytes())
    plan = saved["plan"]
    parent = digest(plan)
    if (parent!=saved["proof"] or plan["protocol"]!=PROTOCOL or plan["models"]!=list(MODELS)
            or plan["capital"]!=100000 or plan["tariff"]!="investor" or plan["version"]!=1):
        raise ValueError("План виртуального наблюдения изменён")
    entries = []
    for file in sorted(folder.glob("????-??-??.json")):
        item = json.loads(file.read_bytes())
        if (item["day"]!=file.stem or item["parent"]!=parent or set(item["accounts"])!=set(MODELS)
                or item["proof"]!=digest({k:v for k,v in item.items() if k!="proof"})):
            raise ValueError("Нарушена цепочка счетов")
        entries.append(item)
        parent = item["proof"]
    return plan,entries


def classify(plan, record, stamp):
    if record["day"]<=plan["after"]:
        return "warmup"
    if not record["main"]:
        return "closed"
    if (record["status"]=="timely" and record["stamp"]>=plan["created"]
            and h2.eligible(record["day"],stamp,plan["after"])):
        return "timely"
    return "late"


def snapshots(plan, records):
    cfg = m5.settings(m5.STORE)
    if cfg["plan"]!=plan["m5"]:
        raise ValueError("Другой архив М5")
    out = {}
    with closing(readonly(m5.STORE/m5.DB)) as db:
        for r in records:
            d = r["day"]
            meta, data = db.execute("SELECT meta,payload FROM receipts WHERE day=? ORDER BY seq LIMIT 1",
                                    (d,)).fetchone()
            sample = json.loads(zlib.decompress(data))
            proof = m5.receipt(sample,cfg)
            if proof!=json.loads(meta) or r["snapshot"]!=proof["fingerprint"] or d!=sample["day"]:
                raise ValueError("Изменился первый снимок "+d)
            for s,b in sample["data"].items():
                kind = m5.classify(b,d)
                # Отсутствие сделок в отдельную минуту допустимо при точном совпадении
                # OHLCV за день. В отсутствующую минуту нельзя исполнить заявку.
                daily = h2.bar(b,d)
                valid = daily is not None if r["main"] else kind in ("weekend","empty")
                if not valid or daily!=r["items"][s]["bar"]:
                    raise ValueError("Нет полной сверки "+s+d)
            out[d] = sample
    return out


def minutes(rows):
    return [(ts[11:16],r["open"],r["high"],r["low"],int(r["volume"]))
            for ts,r in sorted(rows.items()) if "09:00"<=ts[11:16]<"18:55"]


def hourly(rows):
    for start,group in groupby(sorted(rows.items()),key=lambda r:r[0][:13]):
        values = [b for _,b in group]
        yield [start+":00:00",values[0]["open"],max(b["high"] for b in values),
               min(b["low"] for b in values),values[-1]["close"],sum(b["volume"] for b in values)]


class Forward(Combined):
    def cover(self,d):
        return "18:40"


def simulate(v, tape, calendar):
    output = {d:{} for d in calendar}
    for model in MODELS:
        v.history = []
        t = Test("all","investor",version=model)
        account = Forward(v,tape,t)
        days = []
        for d in calendar:
            start = len(account.log)
            sess = SimpleNamespace(main=d in v.main,bars=tape.quotes[d],dividends={})
            v.history.append((d,v.prices[d],sess))
            row = account.tick(d,v.prices[d],sess)
            days.append(row)
            pending = [dict(symbol=s,side=a,model=b,day=c,stop=str(stop))
                       for s,(a,b,c,stop) in sorted(account.pending.items())]
            output[d][model] = plain(dict(equity=float(row["equity"]),positions=row["shares"],
                stops={s:str(p.stop) for s,p in account.book.items()},orders=pending,events=row["events"],
                moves=account.log[start:],cash=row["cash"],unsettled=row["due"],fees=row["fees"],
                borrow=row["carry"],stage=row["stage"]))
        if days:
            shorts.verify(v,tape,t,days,terms_at=lambda s,d:tape.terms[s,d])
    return output


def prepare(records, samples, timely):
    data = inputs()
    past = data["dates"][-420:]
    series = {s:{d:data["series"][s][d] for d in past} for s in NAMES}
    segments = {s:{d:data["segments"][s][d] for d in past} for s in NAMES}
    old = pa_hours.prepare(source())
    if old["key"]!=HOURS:
        raise ValueError("Иная история 1Ч")
    seed = {s:old["data"]["symbols"][s]["rows"][-650:] for s in NAMES}
    main = []
    benchmark = dict(zip(past,data["benchmark"][-len(past):],strict=True))
    bars, terms, prev, levels, quotes = {}, {}, {}, {}, defaultdict(dict)
    for row in records:
        d = row["day"]
        sample = samples[d]
        benchmark[d] = row["index"]
        if row["main"]:
            main.append(d)
        for s in NAMES:
            minute = sample["data"][s]["minutes"]
            seed[s].extend(hourly(minute))
            if not row["main"]:
                continue
            daily = row["items"][s]["bar"]
            previous = next(reversed(series[s]))
            if abs(daily[0]/series[s][previous][3]-1)>.35:
                raise ValueError("Требует сверки корпоративное действие "+s+d)
            series[s][d] = daily
            segments[s][d] = segments[s][previous]
            bars[s,d] = minutes(minute)
            card = sample["cards"][s]
            current = (card["LOTSIZE"],D(str(card["MINSTEP"])))
            prior, volume = prev.get(s,(current,0))
            if current!=prior:
                raise ValueError("Изменились условия "+s+d)
            terms[s,d] = prior
            first = next((r for r in bars[s,d] if r[0]=="10:00"),None)
            quotes[d][s] = quote(s,prior,first[1] if first else None,volume)
            prev[s] = current,first[4] if first else 0
    def eligible(s,d):
        return d in main
    dates = past+main
    orders = decisions(series,segments,dates,benchmark,defaultdict(set),eligible)
    v = Universe(dict(dates=dates,series=series),orders,[])
    v.timely, v.eligible, v.atr, v.levels = timely, eligible, {}, levels
    if records:
        cutoff = (date.fromisoformat(records[-1]["day"])+timedelta(days=1)).isoformat()
        for s in NAMES:
            for size,points,_,_ in frames(seed[s], (4,8),cutoff):
                levels[s,size] = organize(points, main, lambda d:"18:55")
    tape = SimpleNamespace(rows=lambda s,d:bars[s,d],terms=terms,quotes=quotes)
    return simulate(v,tape,[r["day"] for r in records])


def collect(folder=FOLDER):
    plan, prior = journal(folder)
    previous, records = h2.journal()
    config()
    if plan["h2"]!=digest(previous) or [x["source"] for x in prior]!=[x["proof"] for x in records[:len(prior)]]:
        raise ValueError("Изменился исходный журнал H2")
    samples = snapshots(plan,records)
    stamp = now()
    states = [classify(plan,r,datetime.fromisoformat(prior[i]["stamp"]) if i<len(prior) else stamp)
              for i,r in enumerate(records)]
    timely = {r["day"] for r,state in zip(records,states) if state=="timely"}
    results = prepare(records,samples,timely)
    parent = digest(plan)
    for i,(r,state) in enumerate(zip(records,states)):
        written = datetime.fromisoformat(prior[i]["stamp"]) if i<len(prior) else now()
        if state!=classify(plan,r,written):
            raise ValueError("Истёк срок фиксации, повторите сбор")
        d = r["day"]
        item = dict(day=d,status=state,source=r["proof"],stamp=written.isoformat(),
                    parent=parent,accounts=results[d])
        item["proof"] = digest(item)
        save(folder/(d+".json"),encode(item))
        parent = item["proof"]
    return status(folder)


def status(folder=FOLDER):
    plan, entries = journal(folder)
    def account(name):
        history = [r["accounts"][name] for r in entries]
        latest = history[-1] if history else dict(equity=plan["capital"],positions={},orders=[],stops={})
        fills = [dict(day=r["day"],**e) for r in entries for e in r["accounts"][name]["events"]
                 if e["kind"] in ("entry","exit")]
        return dict(**latest, fills=fills, pending=sum(len(x["orders"]) for x in history),
                    curve=[[r["day"],r["accounts"][name]["equity"]] for r in entries])
    return dict(accounts={m:account(m) for m in MODELS},created=plan["created"],after=plan["after"],
        timely=sum(r["status"]=="timely" for r in entries),late=sum(r["status"]=="late" for r in entries),
        through=entries[-1]["day"] if entries else None,proof=entries[-1]["proof"] if entries else digest(plan))


if __name__ == "__main__":
    if "--enable" in sys.argv:
        enable()
    print(collect() if "--collect" in sys.argv else status())
