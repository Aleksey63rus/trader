"""М7. Сведение целевых лотов одной бумаги. Отрицательная разница означает сокращение."""
from dataclasses import dataclass
from datetime import datetime

FAMILY = {"average":"trend","channel":"trend","momentum":"trend","mean":"mean","strength":"strength"}


@dataclass(frozen=True)
class Target:
    symbol: str
    model: str
    issue: str
    lots: int
    reason: str
    known: datetime
    expires: datetime | None
    horizon: str = "D"
    eligible: bool = True


def combine(symbol, actual, ideas, now, caps, *, horizon="D", protective=False):
    if any(type(n) is not int or n<0 for n in [actual,*caps.values()]):
        raise ValueError("Нужны неотрицательные целые лоты")
    seen, excluded = {}, []
    for x in ideas:
        if type(x.lots) is not int or x.lots < 0 or x.model not in FAMILY or not x.issue:
            raise ValueError("Неверная позиция модели")
        key = (x.model,x.issue)
        if x.symbol!=symbol or x.horizon!=horizon or not x.eligible or x.known>now or (x.expires and x.expires<=now):
            excluded.append((x.model,x.issue,x.horizon))
            continue
        if key in seen and seen[key]!=x:
            raise ValueError("Разные версии одного выпуска")
        seen[key] = x
    latest, groups = {}, {}
    for x in sorted(seen.values(),key=lambda x:(x.known,x.issue,x.model)):
        latest[x.model] = x
    votes = sorted(latest.values(),key=lambda x:x.model)
    for x in votes:
        f = FAMILY[x.model]
        groups[f] = max(groups.get(f,0),x.lots)
    # Все заявки описывают одну итоговую позицию, а не независимые счета.
    requested = max(groups.values(),default=actual)
    conflict = any(x.lots>actual for x in votes) and any(x.lots==0 or x.lots<actual for x in votes)
    reasons = []
    target = requested
    if protective:
        target, reasons = 0, ["Защитный выход"]
    elif conflict:
        target, reasons = actual, ["Конфликт решений"]
    elif target > actual:
        limit = min([target,*caps.values()])
        target = max(actual,limit)
        reasons = sorted(k for k,n in caps.items() if n<requested)
    return dict(actual=actual,requested=requested,target=target,delta=target-actual,groups=groups,
                conflict=conflict,limits=reasons,excluded=sorted(set(excluded)),
                votes=[dict(issue=x.issue,model=x.model,lots=x.lots,reason=x.reason) for x in votes])


def confirmed_conflict(issues, symbol, cutoff):
    """МС-5. Отсутствие подтверждённой карты нельзя превратить в голос."""
    rows = [x for x in issues if x["symbol"]==symbol and x["kind"]=="map" and x["frame"]=="W"
            and x["method"]=="TE-2026-12-guide7" and x["captured"]<=cutoff and x["known"]<=cutoff]
    if not rows:
        return None
    newest = max(x["captured"] for x in rows)
    latest = [x for x in rows if x["captured"]==newest]
    if any(not x["confirmed"] or not x["valid"] or x["direction"] not in ("up","down") for x in latest):
        return None
    directions = {x["direction"] for x in latest}
    return directions=={"down"} if len(directions)==1 else None
