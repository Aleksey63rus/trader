"""Последовательные проверки предупреждения на закрытии и через две сессии."""
from collections import defaultdict
from statistics import fmean, median


def signals(q, chart, intraday):
    s = q["side"]
    warning = bool(q.get("warning"))
    junior = s in (chart["h8"],chart["h4"])
    delayed = q["lag"] >= 2
    marks = int(warning)+int(junior)+int(q["pa"])+int(delayed)
    v = intraday.get("rvol")
    return dict(points=marks, band=int(marks>=2)+int(marks>=3), junior=junior,
                reaction=v is not None and v>=2 and intraday["reaction"], hour=v)


def frequency(rows,group):
    if not rows or not all(isinstance(r["turn"],bool) for r in rows):
        raise ValueError("Пустое обучение или неизвестный исход")
    base = fmean(r["turn"] for r in rows)
    sample = [r for r in rows if r["group"]==group]
    estimate = ((sum(r["turn"] for r in sample)+20*base)/(len(sample)+20)
                if len(sample)>=30 else base)
    return len(rows),len(sample),base,estimate


def structure(q, e, card, intraday, index):
    if q["check"]>=q["until"] or q["id"]!=e["id"]:
        raise ValueError("Горизонт")
    instant = signals(dict(q,warning=e["warning"]),card,intraday)
    first = e["first_change"]
    seen = bool(first and first<=q["until"])
    if q["turn"] and not seen:
        raise ValueError("Нет перехода до t+20")
    early = {k:q[k] for k in ("id","symbol","day","side","pa","lag","rvol","until","turn","mixed")}
    early.update(instant,warning=e["warning"],first=first if seen else None,
                 delay=index[first]-index[q["day"]] if seen else None)
    extra = instant["points"] + 2*int(q["held"])
    yield dict(early,stage="t",available=q["day"],group=instant["band"])
    yield dict(early,stage="t2",available=q["check"],group=int(extra>=3)+int(extra>=4),
               held=q["held"],total=extra)


def evaluate(rows):
    """Выбор только по дате созревания. Результаты текущего года закрыты для обучения."""
    result = []
    for year in sorted({r["available"][:4] for r in rows if r["available"][:4]>="2021"}):
        cut = year+"-01-01"
        train = [q for q in rows if q["until"]<cut]
        stats = [frequency(train,i) for i in range(3)]
        for r in rows:
            if not r["available"].startswith(year):
                continue
            n,count,base,p = stats[r["group"]]
            result.append(dict(r,cut=cut,train=n,prior=count,base=base,estimate=p,
                               error=(p-r["turn"])**2,baseline=(base-r["turn"])**2))
    return result


def summarize(rows):
    result = []
    def collect(k,v,items):
        out = dict(key=k,label=str(v),n=len(items))
        if items:
            delays = [q["delay"] for q in items if q["delay"] is not None]
            hits = sum(q["turn"] for q in items)
            out.update(hits=hits,miss=len(items)-hits,mixed=sum(q["mixed"] for q in items),
                frequency=hits/len(items),base=fmean(q["base"] for q in items),
                expected=fmean(q["estimate"] for q in items),early=len(delays),
                delay=median(delays) if delays else None,
                brier=fmean(q["error"] for q in items),baseline=fmean(q["baseline"] for q in items))
        result.append(out)
    collect("all","Все",rows)
    for k,levels in (("side",(1,-1)),("group",(0,1,2)),("cut",sorted({r["cut"] for r in rows}))):
        for v in levels:
            collect(k,v,[r for r in rows if r[k]==v])
    return result


def admitted(summary):
    checks = [r for r in summary if r["key"] in ("side","all")]
    groups = [r for r in summary if r["key"]=="group"]
    return (len(checks)==3 and len(groups)==3 and checks[0]["n"]>=300
            and all(q["n"] and q["brier"]<q["baseline"] for q in checks)
            and all(q["n"]>=50 and abs(q["expected"]-q["frequency"])<=.05 for q in groups))


def validate(history, measurements, days):
    index = {d:i for i,d in enumerate(days)}
    meta = {q["id"]:q for q in history["returns"]}
    bars = {(r["id"],r["size"]):r for r in measurements if r["phase"]=="return"}
    stages = defaultdict(list)
    previous = {}
    for q in sorted(history["sample"],key=lambda r:r["day"]):
        uid = q["id"]
        if (previous.get(q["symbol"],"")>=q["day"] or index[q["until"]]-index[q["day"]]!=20
                or index[q["check"]]-index[q["day"]]!=2):
            raise ValueError("Пересечение или другой горизонт")
        previous[q["symbol"]] = q["until"]
        for row in structure(q,meta[uid],history["cards"][uid],bars[uid,60],index):
            stages[row["stage"]].append(row)
    predictions, metrics, groups, admission = [],[],[],{}
    for stage,rows in stages.items():
        selected = evaluate(rows)
        summary = summarize(selected)
        admission[stage] = admitted(summary)
        metrics.extend(dict(r,stage=stage) for r in summary)
        predictions.extend(selected)
    for size in (1,5,15,60):
        eligible = [r for r in stages["t"] if bars[r["id"],size]["rvol"] is not None]
        for flag in ("spike","reaction","confluence","known"):
            def member(r):
                z = bars[r["id"],size]
                return {"spike":z["spike"],"reaction":z["spike"] and z["reaction"],
                        "confluence":z["spike"] and z["reaction"] and r["pa"],
                        "known":z["spike"] and z["reaction"] and not z["ambiguous"]
                                and not z["gap"]}[flag]
            for yes in (False,True):
                pool = [r for r in eligible if member(r)==yes]
                groups.append(dict(size=size,condition=flag,yes=yes,n=len(pool),
                    change=sum(q["turn"] for q in pool),mixed=sum(q["mixed"] for q in pool)))
    return dict(samples=stages["t"]+stages["t2"],predictions=predictions,summary=metrics,
                accepted=admission,by_volume=groups)
