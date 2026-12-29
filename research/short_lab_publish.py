"""Проверяемый локальный выпуск по срыву отскока. Чтение архива без пересчёта сигналов."""
from dataclasses import replace
from decimal import Decimal as D
from hashlib import sha256
import json
import sys

from market_data.snapshots import digest, encode, checksum
from research import short_lab, short_lab_2022
from research.m1 import save
from research.m678_publish import write_edition
from research.short_lab_evidence import compare
from research.short_lab_plan import HOME, NAMES, SPAN, grid
from research.short_publish import DEAL, EVENTS, TYPES, Table
from web.routers.short_lab import FILES, load, render

DAILY = ("day equity long short long_net short_net fees carry compensation monthly "
         "dividends stage factor resumed margin margin_call shares").split()
TRADE = [*DEAL, "first_fill", "last_cover", "due_session", "late"]
SERIES = ("investor","trader","A","B","index","years")


def catalog(results):
    paired = [t for t in (*grid(), *short_lab_2022.grid())
              if t.case in ("base","block22") and t.side!="long" and t.leverage==1]
    changed = []
    for t in paired:
        one, two = results[t.key], results[replace(t,leverage=2).key]
        if any(one[f]!=two[f] for f in ("final","drawdown_pct","deal_proof","buys","opened")):
            changed.append(t.key)
    extra = [t for t in short_lab_2022.grid() if t.side=="long"]
    if any(results[t.key]["daily_proof"]!=results[replace(t,case="base").key]["daily_proof"] for t in extra):
        raise ValueError("Изменились покупки при ограничении шортов")
    return dict(compared=len(paired), changed=changed, extra_controls=len(extra),
                controls=sum(x["control"] for x in results.values()))


def trade_rows(days, deals, horizon):
    """Сроки ограничены календарём конкретного прогона, без экстраполяции за правую границу."""
    sessions = [d["day"] for d in days[1:] if d["factor"] is not None]
    number = {d:i for i,d in enumerate(sessions)}
    starts,ends = {},{}
    for day in days:
        for event in day["events"]:
            if event["side"] != -1:
                continue
            if event["kind"]=="entry":
                starts.setdefault(event["source"],event["time"])
            elif event["kind"]=="exit" and not event["held"]:
                ends[event["source"]] = event["time"]
    for d in sorted(deals,key=lambda x:(x["opened"],x["symbol"])):
        i = number[d["opened"]] + horizon
        due = sessions[i] if horizon>=0 and i<len(sessions) else None
        late = bool(due and (not d["closed"] or d["closed"]>due))
        if bool(d["closed"]) != (d["source"] in ends):
            raise ValueError("Выкуп не соответствует остатку")
        yield tuple(d[k] for k in DEAL) + (starts[d["source"]],ends.get(d["source"]),due,late)


def add_run(tables, report, case, obj, lookup):
    key = case.key
    stats = report["results"][key]
    days, deals = obj["days"], obj["deals"]
    if (digest(days)!=stats["daily_proof"] or digest(deals)!=stats["deal_proof"]
            or len(days)!=stats["days"]+1 or len(deals)!=stats["opened"]
            or sum(D(d["net"]) for d in deals)!=D(str(stats["short_net"]))):
        raise ValueError("Изменился архив "+key)
    ref = report["results"][case.reference]
    if (ref["period"],ref["guard"],ref["tariff"],ref["scenario"],ref["side"]) != (
            case.period, case.guard,case.tariff,case.case,"long"):
        raise ArithmeticError("Несопоставимые счета")
    if D(str(stats["final"])) != 100000+D(str(stats["long_net"]))+D(str(stats["short_net"]))-D(str(stats["monthly"])):
        raise ArithmeticError("Сверка составляющих капитала")
    table = case.tariff if case.period=="all" else case.period if case.period in SERIES else "years"
    daily = tables[table+".csv"]
    months = {}
    for day in days[1:]:
        daily.add(key,[day[k] for k in DAILY[:-1]]+[encode(day["shares"]).decode()])
        months[day["day"][:7]] = (day["day"],float(day["equity"]))
        for e in day["events"]:
            name = TYPES[e["kind"]]
            dest = "charges.csv" if name=="costs.csv" else name
            tables[dest].add(key,[day["day"]]+[e.get(k) for k in EVENTS[name]])
    if case.case=="base":
        dates, values = zip(*months.values())
        if report["dates"].setdefault(case.period,list(dates))!=list(dates):
            raise ArithmeticError("Месяцы не синхронизированы")
        report["curves"][key] = list(values)
    ids = []
    delays = 0
    for row in trade_rows(days,deals,case.horizon):
        tables["trades.csv"].add(key,row)
        delays += int(row[-1])
        if row not in lookup:
            lookup[row] = len(lookup)
            report["positions"].append(row)
        ids.append(lookup[row])
    if delays!=stats["delayed"]:
        raise ValueError("Не совпал перенос срока")
    report["by_run"][key] = ids


def build():
    data = short_lab.load()
    if data["failed"]:
        raise ValueError("В серии есть неразобранные ошибки")
    results = data["results"]
    evidence = compare(data)
    extra = short_lab_2022.load()
    if extra["patterns"]!=data["patterns"] or set(results)&set(extra["results"]):
        raise ValueError("Серии несовместимы")
    results.update(extra["results"])
    data["availability"] = dict(ledger=extra["ledger"], registration=extra["registration"], after_review=True)
    data.update(checks=catalog(results),dates={},curves={},positions=[],by_run={},fields=TRADE,
                evidence=evidence,span=SPAN,symbols=NAMES)
    tables = {x+".csv":Table(DAILY) for x in SERIES}
    tables["trades.csv"] = Table(TRADE)
    tables.update({"charges.csv" if k=="costs.csv" else k:Table(["day"]+fields)
                   for k,fields in EVENTS.items()})
    for name, rows in (("signals.csv",data["patterns"]), ("evidence.csv",evidence),
                       ("summary.csv",[dict(run=k,**v) for k,v in results.items()])):
        fields = [k for k in rows[0] if k!="run"]
        tables[name] = Table(fields)
        for x in rows:
            tables[name].add(x.get("run",""),[x[k] for k in fields])
    lookup = {}
    for i,t in enumerate((*grid(), *short_lab_2022.grid()),1):
        key = extra["registration"] if t.case=="block22" else data["registration"]
        obj = short_lab.saved(key,t)
        if t.case=="block22" and any(d["opened"][:4]=="2022" for d in obj["deals"]):
            raise ArithmeticError("Новый шорт при недоступном займе")
        add_run(tables,data,t,obj,lookup)
        if i%500==0:
            print(i,flush=True)
    counts = {k:v.count for k,v in tables.items()}
    if (set(FILES)!=set(tables) or counts["summary.csv"]!=2546 or counts["evidence.csv"]!=16
            or sum(counts[s+".csv"] for s in SERIES)!=sum(r["days"] for r in results.values())
            or counts["trades.csv"]!=sum(r["opened"] for r in results.values())
            or counts["fills.csv"]!=sum(r["slices"] for r in results.values())
            or data["checks"]["controls"]!=60):
        raise ValueError("Неполный выпуск")
    files = {k:v.bytes() for k,v in tables.items()}
    data.update(counts=counts,files={k:sha256(v).hexdigest() for k,v in files.items()})
    return data,files


def prepare():
    data,files = build()
    key = digest(data)
    folder = HOME/key
    folder.mkdir(exist_ok=True)
    for name,blob in files.items():
        save(folder/name,blob)
    save(folder/"report.json",encode(data))
    print(key,data["counts"],data["checks"],flush=True)


def prepared(key):
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Неверный ключ")
    folder = HOME/key
    data = json.loads((folder/"report.json").read_bytes())
    if (digest(data)!=key or set(data["files"])!=set(FILES) or data["registration"]!=short_lab.load()["registration"]
            or data["availability"]["registration"]!=short_lab_2022.load()["registration"]):
        raise ValueError("Не совпал выпуск")
    if any(checksum(folder/f)!=data["files"][f] for f in FILES):
        raise ValueError("Не совпала таблица")
    return data,{f:(folder/f).read_bytes() for f in FILES}


if __name__=="__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        args = prepared(sys.argv[2]) if sys.argv[1:2]==["--prepared"] else build()
        write_edition(*args,HOME,render,load,"--verify" in sys.argv)
