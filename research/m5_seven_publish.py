"""Повторная сверка с исходными минутами и публикация на компьютере пользователя."""
from contextlib import ExitStack, closing
from decimal import Decimal as D
from hashlib import sha256
import json
from uuid import uuid4

from backtesting.m5_liquidity import METHODS, limits, report as diagnostic
from market_data.m5_iss import Archive, HOME as PREVIOUS, extract
from market_data.m5_terms import CHANGES, conditions
from market_data.snapshots import ROOT, checksum, digest, encode, readonly
from research.m1 import csv_bytes, save
from research.m5_seven import saved_curve
from research.m5_seven_protocol import (BOOK, CAPITAL, HOME, LONG, NAMES, PERIODS, POLICY, STATS, THROUGH,
                                          VERSION, grid, ledger, register, source_data)
from web.routers.seven import FILES, load, render


def minute_lookup(stack):
    stores = {s:stack.enter_context(closing(readonly(ROOT/"data/markets"/(s+".sqlite")))) for s in NAMES}
    special = {}
    for s in NAMES:
        section = extract(Archive(PREVIOUS/"iss",offline=True), s)
        special[s] = {**section["check"], **section["tail"]}
    cache = {}
    def minute(s,ts):
        if (s,ts) not in cache:
            if ts[:10]>THROUGH:
                raise ValueError("Дата вне среза")
            if ts[:10]=="2026-11-06" or ts[:10]>="2026-12-22":
                b = special[s][ts]
                raw = b["open"],b["low"],b["volume"]
            else:
                raw = stores[s].execute("SELECT open,low,volume FROM candles WHERE timeframe='1M' AND ts=?",
                                        (ts,)).fetchone()
            if not raw:
                raise ValueError(f"Не найдена исходная минута {s} {ts}")
            cache[s,ts] = tuple(D(str(x)) for x in raw)
        return cache[s,ts]
    return minute


def check_fill(run,day,m,lookup):
    s=m["symbol"]
    op,low,volume=lookup(s,day+" "+m["time"]+":00")
    lot,tick=conditions(s,day)
    policy=POLICY[run.profile]
    offset=(policy.slippage+policy.half_spread)*tick
    reference = D(m["price"])+(-offset if m["kind"]=="buy" else offset)
    stop = m["reason"] in ("Защита","Разрыв через защиту")
    if (m["actual_volume"]!=volume or m["quantity"]%lot or (not stop and reference!=op)
            or (stop and not low<=reference<=op) or m["quantity"]>m["daily_cap"]):
        raise ValueError(f"Минутная проверка сделки {run.key} {s} {day}")


def cash_pause(curve):
    start = len(curve)
    while start and curve[start-1]["paused"] and not curve[start-1]["shares"]:
        start -= 1
    return dict(cash_pause=curve[start]["day"] if start<len(curve) else None, idle=len(curve)-start)


def statements(data,proof,streams):
    summary, events, trades, exceptions, failed = [],[],[],[],[]
    daily = []
    for p in PERIODS:
        attempts = [e["body"] for e in ledger.history(BOOK,streams[p])["events"] if e["kind"]=="attempt"]
        for item in attempts:
            if item["status"]!="finished":
                failed.append(dict(cell=item["parameters"]["cell"],reason=item["note"]))
        official = {e["parameters"]["cell"]:e["metrics"] for e in attempts if e["status"]=="finished"}
        if set(official)!={r.key for r in grid(p)}:
            raise ValueError("Пропущена попытка")
        for run in grid(p):
            row = data["results"][run.key]
            if {k:row[k] for k in STATS}!=official[run.key]:
                raise ValueError("Итог не совпадает с М2")
            cells = saved_curve(proof,run)
            if digest(cells)!=row["daily_proof"]:
                raise ValueError("Не совпадает дневной баланс")
            row.update(cash_pause(cells))
            row["usable_volume"] = not row["over_volume"]
            row["full_benchmark"] = not data["results"][run.comparison]["blocked"]
            summary.append(dict(run=run.key, **{k:v for k,v in row.items() if k!="paired"},
                                annual=row.get("paired",{}).get("annual_difference"),
                                lower=row.get("paired",{}).get("lower")))
            for entry in cells:
                daily.append(dict(run=run.key,day=entry["day"],equity=entry["equity"],cash=entry["cash"],
                                  due=entry["due"],income=entry["income"],paused=entry["paused"],
                                  shares=entry["shares"],fees=entry["fees"],friction=entry["friction"],
                                  pending=entry["pending"]))
                for e in entry["events"]:
                    item = dict(run=run.key,day=entry["day"],**{k:e.get(k) for k in
                        ("time","symbol","kind","reason","source","entry_source","quantity","price","fee",
                         "amount","settles","pnl","risk","stop","daily_cap","actual_volume","exceeds_tenth")})
                    if item["pnl"] is not None:
                        item["pnl"] = D(item["pnl"])
                    if e["kind"] in ("buy","sell"):
                        trades.append(item)
                        if e["exceeds_tenth"]:
                            exceptions.append(item)
                    else:
                        events.append(item)
    if len(daily)!=data["balances"] or len(trades)!=sum(r["fills"] for r in summary):
        raise ValueError("Потеря дневных записей или исполнений")
    run_names = {run.key:run for p in PERIODS for run in grid(p)}
    with ExitStack() as stack:
        lookup = minute_lookup(stack)
        for trade in trades:
            check_fill(run_names[trade["run"]],trade["day"],trade,lookup)
    data.update(exceptions=json.loads(json.dumps(exceptions,default=str)), failed=failed,
                fills=len(trades),invalid=sum(r["over_volume"]>0 for r in summary),
                flagged=sum(r["beyond"]>0 for r in summary))
    return dict(summary=summary,trades=trades,events=events,daily=daily,exceptions=exceptions)


def assemble():
    source, main, dividends, terms, fingerprint = source_data()
    proof, streams = register(fingerprint)
    data = json.loads((HOME/("results-"+proof+".json")).read_bytes())
    if (data["protocol"]!=proof or data["source"]!=fingerprint or ledger.audit(BOOK)!=data["ledger"]
            or len(data["results"])!=470 or data["admission"]):
        raise ValueError("Нарушена привязка к плану")
    raw = statements(data,proof,streams)
    volume = [v for rows in source.values() for v in limits(rows)]
    stats,flat = {},[]
    for label,(lo,hi) in {"history":("2015-01-01",THROUGH),**LONG}.items():
        stats[label] = {}
        for name in ("all",*NAMES):
            sample = [r for r in volume if lo<=r["date"]<=hi and name in ("all",r["symbol"])]
            quality = diagnostic(sample)
            stats[label][name] = quality
            for kind in ("metrics","matched"):
                for method in METHODS:
                    flat.append(dict(period=label,group=name,subset=kind,method=method,
                                     **quality[kind][method]))
    for r in dividends:
        r["period"] = next((p for p,(a,b) in LONG.items() if a<=r["ex"]<=b),None)
    raw.update(dividends=dividends, terms=terms, liquidity=volume, limits=flat)
    files = {name+".csv":csv_bytes(rows) for name,rows in raw.items()}
    if set(files)!=set(FILES) or not all(files.values()):
        raise ValueError("Не все выгрузки построены")
    data.update(files={name:sha256(blob).hexdigest() for name,blob in files.items()},version=VERSION,
                through=THROUGH,periods=PERIODS,symbols=list(NAMES),conditions=terms,dividends=dividends,
                changes=CHANGES,liquidity=stats,capital=CAPITAL,minutes=sum(r["minutes"] for rows in source.values()
                for r in rows if r["primary"]),primary=len(main))
    return data,files


def publish(verify=False):
    report,files=assemble()
    proof=digest(report)
    path=HOME/proof
    html=render(report,offline=True)
    target=path/digest(html)
    if verify:
        saved, key=load(HOME)
        if key!=proof or (target/"index.html").read_bytes()!=html.encode("utf8") or render(saved,True)!=html:
            raise ValueError("Отчёт не воспроизведён")
        for name in files:
            if checksum(path/name)!=report["files"][name]:
                raise ValueError(f"Изменилась таблица {name}")
    else:
        target.mkdir(exist_ok=True,parents=True)
        save(path/"report.json",encode(report))
        for name, blob in files.items():
            save(path/name,blob)
        save(target/"index.html",html.encode("utf8"))
        for file, value in ((path/"edition",target.name),(HOME/"published",proof)):
            tmp=file.with_name(uuid4().hex+".tmp")
            save(tmp,value.encode("ascii"))
            tmp.replace(file)
    print(target/"index.html",report["balances"],report["fills"],len(report["exceptions"]),report["failed"])


if __name__=="__main__":
    import sys
    publish("--verify" in sys.argv)
