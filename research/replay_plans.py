"""H13. Наборы заявок до исполнения. Оценки на t+20 сюда не поступают."""
from research.pulse_intervals import cohort
from research.pulse_mix import component


def inside(c,days):
    return days[0]<=c.get("origin_day",c["day"]) and c.get("through",c["end"])<=days[-1]


def setup(original,x,y,observed):
    core = [c for c in original if c["owner"]!="sweep"]
    local = {q["symbol"] for q in observed["scope"] if q["local"]}
    points = cohort(observed["rows"],local)
    same = [c for c in x["items"] if c["id"] in points]
    if len(points)!=len(same) or len(same)!=431:
        raise ValueError("Изменилось пересечение H12")
    events = {e["id"]:e for e in y["returns"]}
    levels = []
    selected = {k:[] for k in ("level","pa","volume","together","clean")}
    for c in same:
        uid = c["id"]
        e,p = events[uid],points[uid][15]
        if not e["known"]<e["breach"]<=p["day"]==c["day"]<c["start"] or p["n"]!=20:
            raise ValueError("Неизвестная опора или база "+uid)
        vol = p["spike"] and p["reaction"]
        confirmed = bool(c["confirmation"])
        flags = dict(level=True,pa=confirmed,volume=vol,together=vol and confirmed,
                     clean=vol and confirmed and not (p["ambiguous"] or p["gap"]))
        levels.append(dict(id=uid,symbol=c["symbol"],day=c["day"],side=c["side"],known=e["known"],
            breach=e["breach"],price=e["level"],bar=p["start"],ready=p["known"],relative=p["rvol"],
            close=p["close"],reaction=p["reaction"],gap=p["gap"],ambiguous=p["ambiguous"],
            patterns=" ".join(e["pa"]),**flags))
        for k,active in flags.items():
            if active:
                selected[k].append(c)
    strategies = dict(base=core,noPL=[c for c in core if component(c)!="P"],**selected)
    strategies["local"] = [c for c in core if c["symbol"] in local]
    strategies["add15"] = core+selected["volume"]
    strategies["addPA"] = core+selected["together"]
    return strategies,levels


def alerts(x,y):
    # Баллы H12 на закрытии возврата. Удержание получает два балла лишь на t+2.
    returns = {c["id"]:c for c in x["items"] if c["kind"]=="return"}
    waits = {c["source_id"]:c for c in y["waits"]}
    active = {"now":[],"wait":[],"strong":[]}
    records = []
    for e in y["returns"]:
        uid = e["id"]
        c,chart = returns[uid],y["cards"][uid]
        side = c["side"]
        if chart["d1"]!=-side:
            continue
        score = (int(bool(e["warning"]))+int(side in (chart["h4"],chart["h8"]))
                 +int(bool(e["pa"]))+int(e["lag"]>=2))
        active["now"].append(c)
        later = waits.get(uid)
        if later and (later["day"]!=e["check"] or later["held"]!=e["held"]
                      or later["start"]<=later["day"] or later["side"]!=side):
            raise ValueError("Сдвиг предупреждения "+uid)
        approved = bool(later and later["held"])
        if approved:
            active["wait"].append(later)
            if score+2>=4:
                active["strong"].append(later)
        records.append(dict(id=uid,symbol=c["symbol"],day=c["day"],side=side,score=score,
            check=e["check"],retained=e["held"],eligible=e["eligibility"],wait=approved,
            strong=approved and score>=2,delayed_id=later["id"] if later else ""))
    return active,records
