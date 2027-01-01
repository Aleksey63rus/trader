"""H11. Только отдельная проверка минут, без замены входов в финансовом опыте."""
from contextlib import closing
from statistics import fmean
import sys

from market_data.m5_iss import Archive, candles
from market_data.snapshots import ROOT, digest, readonly
from research.exit_data import inputs
from research.fractal_data import HOME as H3, windows
from market_data.moex_hours import hours as schedule
from research.pa_hours import roll
from research.transition_config import HOME, store

# Первое достижение в основной сессии. Если его нет, отмечаем раннее касание. Показать и соседние минуты.
POINTS = [("08-13",3218,-1), ("08-24",2484.5,-1), ("08-31",2241,1),
          ("09-03",2484.5,1), ("09-04",2688,1), ("09-11",2484.5,-1),
          ("09-14",2630.5,1), ("09-22",2809.5,1), ("10-13",3325,1)]
FIELDS = ("open","high","low","close","volume")


def partition(rows, hours, day):
    """Отдельно проверяем каждый час. Несходящиеся объёмы нельзя распределять по минутам."""
    result, gaps = {}, []
    if any(not (r[3] > 0 and r[3] <= min(r[1],r[4]) <= max(r[1],r[4]) <= r[2]
                and r[5] > 0 and r[5] == int(r[5]) and r[0][:10]==day) for r in rows):
        raise ValueError("Неверная минута " + day)
    if any(b[0]<=a[0] for a,b in zip(rows,rows[1:])):
        raise ValueError("Повтор минуты")
    # Сравнение по типу сессии, включая последний неполный основной час.
    session = schedule(day,primary=True)
    for h in range(7,19):
        tag = f"{day} {h:02d}"
        ref = hours.get(tag+":00:00")
        group = [r for r in rows if r[0].startswith(tag)]
        if not ref or not group or roll(group)!=[ref[k] for k in FIELDS]:
            gaps.append(tag)
        else:
            result.update({r[0][11:16]:r[1:] for r in group if r[0][11:16]<session.end})
    return result,gaps


def run(fetch=False,verify=False):
    panel = inputs()
    s = "OZON"
    _, start, end = next(r for r in windows(panel) if r[0]==s)
    hours = candles(Archive(H3/"iss",offline=True).get,s,60,start,end)
    archive = Archive(HOME/"iss",offline=not fetch)
    days = panel["dates"]
    dates = sorted({"2026-"+k for k,_,_ in POINTS})
    window = days[days.index(dates[0])-20:days.index(dates[-1])+1]
    tape, log, examples = {}, [], []
    with closing(readonly(ROOT/"data/markets/OZON.sqlite")) as db:
        db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        if meta["ticker"]!=s or meta["board"]!="TQBR":
            raise ValueError("Не OZON TQBR")
        for day in window:
            rows = list(db.execute("SELECT ts,open,high,low,close,volume FROM candles "
                "WHERE timeframe='1M' AND ts>=? AND ts<=? ORDER BY ts",(day,day+" 23:59:59")))
            daily = panel["series"][s][day][:5]
            diff = roll(rows)[4]-daily[4]
            valid, missing = partition(rows,hours,day)
            original = list(missing)
            if missing:
                source = candles(archive.get,s,1,day,day)
                fresh = [[t,*(v[k] for k in FIELDS)] for t,v in source.items()]
                verified, still = partition(fresh,hours,day)
                if not still and roll(fresh)==daily:
                    valid, missing, rows = verified, still, fresh
            if roll(rows)[:4]!=daily[:4]:
                raise ValueError("Цены не сошлись " + day)
            tape[day] = valid
            log.append(dict(day=day,local_volume_gap=diff, unverified=original, remaining=missing,
                            minutes=len(valid), proof=digest(valid)))
    for suffix,level,side in POINTS:
        day = "2026-"+suffix
        i = days.index(day)
        if next(r["remaining"] for r in log if r["day"]==day):
            raise ValueError("Нельзя определить первое касание " + day)
        group = tape[day]
        field = 1 if side>0 else 2
        stamps = sorted(group)
        session = schedule(day,primary=True)
        hits = [k for k,t in enumerate(stamps) if (group[t][field]-level)*side>=0]
        main = next((k for k in hits if session.contains(stamps[k])),None)
        if not hits:
            raise ValueError("Нет касания "+day)
        first = hits[0] if main is None else main
        for j in range(max(0,first-1),min(len(stamps),first+2)):
            ts = stamps[j]
            phase = session.phase(ts)
            previous = [tape[d][ts][-1] for d in days[i-20:i] if ts in tape[d]
                        and schedule(d,primary=True).phase(ts)==phase]
            mean = fmean(previous) if len(previous)==20 else None
            examples.append(dict(day=day, time=ts, level=level, side=side, offset=j-first, phase=phase,
                first_seen=stamps[hits[0]], primary_hit=main is not None,
                **dict(zip(FIELDS,group[ts],strict=True)), n=len(previous), mean=mean,
                relative=round(group[ts][-1]/mean,6) if mean else None))
    print([(q["day"],q["time"],q["relative"]) for q in examples if not q["offset"]])
    print("Сессии",len(log),"минуты",sum(q["minutes"] for q in log),"уточнения",
          [q["day"] for q in log if q["unverified"]],len(archive.requests))
    store("minutes", dict(examples=examples, log=log, requests=archive.requests), verify)


if __name__=="__main__":
    run("--fetch" in sys.argv,"--verify" in sys.argv)
