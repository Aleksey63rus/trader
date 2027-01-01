"""H12. Проверка доступности, четырёх интервалов и активации стоп-заявки."""
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import sys

from backtesting.adapt import MAIN, queue
from backtesting.structure import execute
from market_data.m5_iss import Archive, candles
from market_data.snapshots import digest, readonly
from research.exit_data import inputs
from research.exit_scale import factor
from research.fractal_data import HOME as H3, windows
from research.fractal_publish import WIDE, load
from research.pulse_config import HOME, check, store
from research.pulse_sources import local, selection
from research.rotation_mix import inputs as portfolio
from research.rotation_study import read as h10, PIVOTS
from research.rotation_tape import tapes
from research.transition_config import read as h11
from research.transition_study import SIGNALS
from trend_models.pulse import (SIZES, check_bar, clock, compress, hourly_match, measure,
                                slots, summarize)

FIELDS = ("open","high","low","close","volume")


def read_db(db, frame, start, end):
    return db.execute("SELECT ts,open,high,low,close,volume FROM candles WHERE timeframe=? "
                      "AND ts>=? AND ts<=? ORDER BY ts",(frame,start+" 00:00:00",end+" 23:59:59"))


def bars(archive,s,unit,start,end):
    for ts,row in candles(archive.get,s,unit,start,end).items():
        yield (ts,*(row[k] for k in FIELDS))


def append_hours(dest,rows,overwrite=False):
    prev = ""
    for r in rows:
        ts = r[0]
        if ts<=prev or ts[13:]!=":00:00" or not check_bar(r):
            raise ValueError("Неверный час "+ts)
        prev = ts
        if "10"<=ts[11:13]<="17":
            d, h = ts[:10],int(ts[11:13])
            if h in slots(d):
                if overwrite:
                    dest[d][h] = r[1:]
                else:
                    dest[d].setdefault(h,r[1:])


def local_signals(db,s,days,tail):
    """Отдельная панель 2026. Скользящее окно до сигнала, без влияния на H11."""
    daily = {r[0][:10]:r for r in read_db(db,"D","2025-08-01","2026-12-21") if check_bar(r)}
    daily.update({r[0][:10]:r for r in tail if check_bar(r)})
    result = []
    for i,d in enumerate(days):
        if not d.startswith("2026") or d not in daily or factor(s,d)!=factor(s,days[i-60]):
            continue
        past = [daily.get(t) for t in days[i-60:i]]
        if not all(past):
            continue
        _,o,h,l,c,v = daily[d]
        for side,level in [(1,min(t[3] for t in past)),(-1,max(t[2] for t in past))]:
            if l<level<h and side*(c-level)>0 and side*(past[-1][4]-level)>0:
                result.append(dict(id=f"{s}/{d}/local/{side}", side=side,
                    symbol=s,day=d,level=level,breach=d))
    return result


def minute_rows(records, d, refs, gaps):
    valid = []
    for h, rows in groupby(records,lambda r:int(r[0][11:13])):
        if h not in slots(d):
            continue
        group = [(h*60+int(q[0][14:16]),*q[1:]) for q in rows]
        if hourly_match(group,refs.get(h)):
            valid.extend(group)
        else:
            gaps.append(h)
    return valid


def verify_minutes(s,refs,stream,repair=None):
    good, log = {}, []
    for day,rows in stream:
        bad = []
        items = minute_rows(rows,day,refs[day],bad)
        initial = list(bad)
        if bad and repair:
            fresh = list(bars(repair,s,1,day,day))
            pending = []
            candidate = minute_rows(fresh,day,refs[day],pending)
            if {t[0]//60 for t in items} < {t[0]//60 for t in candidate}:
                items,bad = candidate,pending
        valid = {r[0]//60 for r in items}
        missing = sorted(set(slots(day))-valid)
        log.append(dict(symbol=s,day=day,minutes=len(items),missing=missing,source_errors=initial,invalid=bad,
                        proof=digest(items)))
        if items:
            good[day] = items
    return good,log


def replay(m,c,minutes):
    item,b,_ = queue(m,[c],{},MAIN,100000,100000,0)[0]
    d = c["start"]
    result = dict(id=c["id"],symbol=c["symbol"],side=c["side"],day=c["day"],start=d,
                  trigger=b["trigger"],sl=b["sl"],budget=b["n"],why=b["why"])
    if not b["n"]:
        return result
    mins = [(clock(t),o,h,l,int(v)) for t,o,h,l,_,v in minutes]
    hours = [r for r in m.tape[c["symbol"]][d]["bars"] if int(r[0][:2]) in slots(d)]
    for name,rows in (("minute",mins),("hour",hours)):
        order,reason,touch = execute(item,b,rows,"investor")
        result[name] = reason
        result[name+"_touch"] = touch
        if order:
            result.update({name+"_price":order["px"],name+"_qty":order["quantity"],
                           name+"_time":order["tag"]})
    return result


def inspect(s,events,days,num,refs,minutes,local_ids,offline):
    # Не считаем отсутствие отдельной минуты нулём. Сверка выполняется по часу.
    cache = {60:{}}
    complete = {}
    for d,group in refs.items():
        cache[60][d] = {h*60:group[h] for h in sorted(group)}
    for d,rows in minutes.items():
        complete[d] = set(slots(d))=={r[0]//60 for r in rows}
    for size in (1,5,15):
        cache[size] = {d:compress(rows,size) for d,rows in minutes.items()}
    records = []
    for phase,event in events:
        d = event["breach"] if phase=="breach" else event["day"]
        i = num[d]
        if i<20:
            raise ValueError("Короткое окно")
        prior = days[i-20:i] if factor(s,d)==factor(s,days[i-20]) else []
        scale = 1 if event["id"] in local_ids else float(factor(s,d))
        for size in SIZES:
            rows = cache[size].get(d,{})
            ok = set(refs[d])==set(slots(d)) if size==60 else complete.get(d,False)
            point = measure(dict(event,level=event["level"]/scale),phase,size,rows,
                            [cache[size].get(t) for t in prior],ok)
            if scale!=1:
                for k in ("opening","high","low","close","level"):
                    if k in point:
                        point[k] = round(point[k]*scale,8)
            if event["id"] in local_ids:
                point["phase"] = "local"
            point["source"] = "H3/1H" if size==60 and event["id"] not in local_ids else (
                "sqlite / ISS" if offline else "ISS")
            records.append(point)
    return records,complete


def run(verify=False, fetch=False):
    check()
    paths = local()
    master = inputs()
    days = master["dates"]
    num = {d:i for i,d in enumerate(days)}
    y = h11("signals",SIGNALS)
    active = h10("pivots",PIVOTS)
    _,m,_ = portfolio()
    if tapes(m)[1]!=active["links"]:
        raise ValueError("Календарь H10")
    plans = {c["id"]:c for c in active["items"] if c["kind"] in ("return","test")}
    tests = defaultdict(list)
    for q in y["returns"]:
        tests[q["symbol"]].extend([("breach",q),("return",q)])
    for q in y["tests"]:
        tests[q["symbol"]].append(("test",dict(q,level=q["ref"])))
    h3, remote = Archive(H3/"iss",offline=True),Archive(HOME/"iss",offline=not fetch)
    targets = {s:(a,b,uid) for s,a,b,uid in selection(master,y,paths)}
    all_hours = {s:(a,b) for s,a,b in windows(master)}
    scope, records, log, fills = [],[],[],[]
    for s in sorted(set(paths)|all_hours.keys(),key=lambda k:(k not in paths,k)):
        refs = defaultdict(dict)
        if s in all_hours:
            append_hours(refs,bars(h3,s,60,*all_hours[s]),True)
        events = tests[s]
        extra = []
        orders = [plans[q["id"]] for phase,q in events if phase!="breach"]
        focus = ""
        minutes,detail = {},[]
        if s in paths:
            with closing(readonly(paths[s])) as db:
                db.execute("BEGIN")
                start,end = "2026-12-22","2026-12-25"
                tail = list(bars(remote,s,24,start,end))
                extra = local_signals(db,s,days,tail)
                events.extend(("return",q) for q in extra)
                # Временной диапазон заполнения местных часов не расширяет архив H3.
                append_hours(refs,read_db(db,"1H","2025-10-01","2026-12-21"))
                append_hours(refs,bars(remote,s,60,start,end))
                times = set()
                for phase,q in events:
                    i = num[q["breach"] if phase=="breach" else q["day"]]
                    times.update(days[i-20:i+1])
                times.update(q["start"] for q in orders)
                items = ((d,read_db(db,"1M",d,d) if d<start else bars(remote,s,1,d,d))
                         for d in sorted(times))
                minutes,detail = verify_minutes(s,refs,items,remote)
        elif s in targets:
            a,b,focus = targets[s]
            raw = list(bars(remote,s,1,a,b))
            if focus in plans:
                d = plans[focus]["start"]
                if d!=days[num[b]+1]:
                    raise ValueError("Сдвиг заявки")
                raw.extend(bars(remote,s,1,d,d))
            items = ((d,rows) for d,rows in groupby(raw,lambda r:r[0][:10]) if d in num)
            minutes,detail = verify_minutes(s,refs,items)
        pts,complete = inspect(s,events,days,num,refs,minutes,{q["id"] for q in extra},s in paths)
        for c in orders:
            d = c["start"]
            if complete.get(d):
                k = float(factor(s,d))
                rows = [(t,round(o*k,8),round(h*k,8),round(l*k,8),round(p*k,8),v)
                        for t,o,h,l,p,v in minutes[d]]
                fills.append(replay(m,c,rows))
        log.extend(detail)
        records.extend(pts)
        scope.append(dict(symbol=s,local=s in paths,focus=focus,extra=len(extra),plans=len(orders),
            first=min(minutes,default=""),last=max(minutes,default=""),days=len(minutes),
            minutes=sum(len(r) for r in minutes.values()),complete=sum(complete.values()),
            **{"n"+str(k):sum(q["size"]==k and q["rvol"] is not None for q in pts) for k in SIZES}))
        print(s,len(records),scope[-1]["minutes"],scope[-1]["n1"],flush=True)
    h3.requests.sort(key=lambda r:r["url"].split("/securities/")[-1].split("/")[0])
    if digest(h3.requests)!=load("wide.z",WIDE)["proof"]:
        raise ValueError("Снимок H3")
    store("intraday",dict(rows=records,scope=scope,log=log,orders=fills,summary=summarize(records),
          requests=remote.requests,history=SIGNALS,hours=digest(h3.requests)),verify)


if __name__=="__main__":
    run("--verify" in sys.argv, "--fetch" in sys.argv)
