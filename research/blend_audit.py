"""От сигнала до денег. Сопоставление фактических входов с одиночным счётом."""
from collections import Counter
from decimal import Decimal as D

from market_data.m5_terms import conditions
from research.blend_plan import CAPITAL
from risk.sizing import money


def positions(curve,market):
    opened,positions={},{}
    for row in curve:
        d=row["day"]
        for e in row["events"]:
            s=e["symbol"]
            if e["kind"]=="right":
                positions[opened[s]]["profit"]+=D(e["amount"])
            if e["kind"] not in ("buy","sell"):
                continue
            source=e["source"]
            if e["kind"]=="buy":
                if s not in opened:
                    if source in positions:
                        raise ValueError("Повтор позиции")
                    opened[s]=source
                    positions[source]=dict(symbol=s,opened=d,model=e["model"],profit=D(0),shares=0)
                if opened[s]!=source:
                    raise ValueError("Две позиции")
                positions[source]["shares"]+=e["quantity"]
                positions[source]["profit"]-=D(e["amount"])
            else:
                if opened[s]!=source:
                    raise ValueError("Пропущена покупка")
                positions[source]["profit"]+=D(e["amount"])
                if not e["remaining"]:
                    del opened[s]
    for s,source in opened.items():
        d=next(r["day"] for r in reversed(curve) if r["day"] in market.rows[s])
        positions[source]["profit"]+=money(D(str(market.rows[s][d]["close"]))*curve[-1]["shares"][s])
    if sum(p["profit"] for p in positions.values())+CAPITAL!=D(curve[-1]["equity"]):
        raise ValueError("Не сходится вклад позиций")
    return positions


def decision_index(curve):
    answers={}
    for row in curve:
        for e in row["events"]:
            kind,s=e["kind"],e["symbol"]
            if kind=="vote" and e["entries"]:
                note={"keep":"Уже в портфеле","sell":"Выход владельца","conflict":"Конфликт",
                      "confirm":"Нет подтверждения","buy":"Без исполнения"}[e["action"]]
                answers[s+"/"+row["day"]]=note
            if kind=="budget" and not e["lots"]:
                answers[s+"/"+e["source"]]=e["reason"]
            if kind=="expired":
                answers[s+"/"+e["source"]]="Срок"
    return answers


def displacement(period,curves,market):
    """Поздние исходы прикрепляются к решениям исключительно для объяснения."""
    solo={m:positions(curves[f"{period}/{m}/base"],market) for m in ("average","channel","mean","strength")}
    for target in ("average_both/base","pair/base","pair/corr","pair_both/base","pair_both/weighted"):
        run=f"{period}/{target}"
        actual=positions(curves[run],market)
        reasons=decision_index(curves[run])
        for model,entries in solo.items():
            if target.startswith("average_") and model=="channel":
                continue
            if target.startswith("pair/") and model in ("mean","strength"):
                continue
            for source,one in entries.items():
                two=actual.get(source)
                if two and model==two["model"]:
                    why="Совпал вход"
                elif two:
                    why="Другой владелец"
                else:
                    why=reasons[source]
                lot,_=conditions(one["symbol"],one["opened"])
                yield dict(run=run,model=model,source=source,opening=one["opened"],symbol=one["symbol"],
                           solo_lots=one["shares"]//lot,actual_lots=two["shares"]//lot if two else 0,
                           reason=why,owner=two["model"] if two else None,solo_result=float(one["profit"]),
                           joint_result=float(two["profit"]) if two and model==two["model"] else None)


def explained(rows):
    groups={}
    for r in rows:
        a=groups.setdefault((r["run"],r["model"]),dict(solo=0,matched=0,smaller=0,other=0,
                            missed=0,solo_net=D(0),kept_net=D(0),missed_net=D(0),joint_net=D(0),why=Counter()))
        a["solo"]+=1
        a["solo_net"]+=D(str(r["solo_result"]))
        if r["joint_result"] is not None:
            a["matched"]+=1
            a["smaller"]+=r["actual_lots"]<r["solo_lots"]
            a["kept_net"]+=D(str(r["solo_result"]))
            a["joint_net"]+=D(str(r["joint_result"]))
        else:
            a["other"]+=int(r["owner"] is not None)
            a["missed"]+=1
            a["missed_net"]+=D(str(r["solo_result"]))
            a["why"][r["reason"]]+=1
    for (run,model),x in groups.items():
        if x["kept_net"]+x["missed_net"]!=x["solo_net"]:
            raise ValueError("Пропущен вход")
        x["why"]=dict(x["why"].most_common())
        yield dict(run=run,model=model,**{k:float(v) if isinstance(v,D) else v for k,v in x.items()})
