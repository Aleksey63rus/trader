"""H10. Сначала сигнал, затем полное закрытие, только потом резерв следующей заявки."""
from collections import defaultdict

from backtesting.structure import path
from risk.shorts import allowed
from trend_models.adapt import protect


def unique(items):
    """При конфликте двух направлений нет разрешения на разворот."""
    groups = defaultdict(list)
    for item in items:
        groups[item["symbol"],item["day"]].append(item)
    return [min(group,key=lambda c:c["id"]) for group in groups.values()
            if len({c["side"] for c in group})==1]


class Rotation:
    def __init__(self,market,signals,flip):
        self.tape,self.calendar = market.tape,market.calendar
        self.number,self.rates = market.number,market.rates
        self.turns = defaultdict(dict)
        self.orders = {}
        self.log = []
        self.flip = flip
        for c in unique(signals):
            self.turns[c["symbol"]][c["day"]] = c["side"]
            self.orders[c["symbol"],c["start"]] = c

    def simulate(self,c,fee,frame):
        dates = self.calendar[self.number[c["start"]]:self.number[c.get("through",c["end"])]+1]
        return path(c,dates,self.tape[c["symbol"]],fee,frame,turns=self.turns[c["symbol"]])

    def after_close(self,order,trade,tomorrow,signal,fills):
        s = order["symbol"]
        d = trade["exit"][:10]
        c = self.orders.get((s,d))
        # Если часть закрывалась несколько дней, вчерашнее событие не является причиной.
        row = dict(id=order["id"],exit=trade["exit"],symbol=s,side=order["side"],
                   net=trade["net"],reason="Только закрытие",reverse="")
        self.log.append(row)
        if not self.flip:
            return None
        if not c or c["side"]!=-order["side"] or c["day"]!=signal or c["day"]<order["start"]:
            row["reason"] = "Пропущена первая сессия"
            return None
        if any(stamp[:10]!=d for stamp,_,_,_ in fills):
            row["reason"] = "Выход частями"
            return None
        row["signal"] = c["day"]
        a,b = self.tape[s][d],self.tape[s].get(tomorrow,{})
        if (not b.get("member") or not b.get("terms") or a["factor"]!=b["factor"]
                or c["side"]<0 and not allowed(tomorrow,"10:00")):
            row["reason"] = "Условия или запрет"
            return None
        if c["side"]*(a["low" if c["side"]==1 else "high"]-c["invalidation"])<=0:
            row["reason"] = "Опора нарушена до переворота"
            return None
        lot,tick = b["terms"]
        result = dict(c,id=c["id"]+"/flip",start=tomorrow,previous=b["volume"],lot=int(lot),
                      tick=float(tick),origin=order["id"])
        result["invalidation"] = protect(result,"own")[0]
        row.update(reason="В очереди",reverse=result["id"])
        return result

    def reconcile(self,a):
        closed = {t["id"]:t for t in a["trades"]}
        decisions = {r["id"]:r["action"] for r in a["decisions"]}
        if len(self.log)!=sum(t["reason"]=="Разворот" for t in a["trades"]):
            raise ValueError("Потеряно закрытие")
        for x in self.log:
            ref = x["reverse"]
            if not ref:
                continue
            x["reason"] = decisions[ref]
            if ref in closed:
                t = closed[ref]
                if t["side"]!=-x["side"] or t["entry"][:10]<=x["exit"][:10] or t["symbol"]!=x["symbol"]:
                    raise ValueError("Переворот до закрытия")
                x.update(entry=t["entry"],reverse_net=t["net"],price=t["price"],sl=t["sl"],
                         end=t["exit"],reverse_px=t["exit_price"])
