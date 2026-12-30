"""H7. Сначала формируется весь пакет заявок, затем раскрывается час исполнения."""
from collections import Counter, defaultdict
from decimal import Decimal as D
from math import isclose

from backtesting.adaptive_exit import evaluate, prepare_path
from backtesting.continuity import slice_order
from backtesting.management import simulate
from market_data.continuity import settlements
from risk.shorts import policy
from trend_models.selection import Reversal, eligible, exit_rule


def queue(candidates,plan,held,nav,free,opening):
    """Допустимы только цены начала 10Ч и сведения с прошлого закрытия."""
    occupied = set(held)
    counts = Counter(p["order"]["sector"] for p in held.values())
    capital = D(str(nav))
    cash = D(str(free))
    batch = []
    for c in sorted(candidates,key=lambda q:(-q["scores"][plan.rank],q["symbol"])):
        issuer,sector = c["issuer"],c["sector"]
        op = D(str(opening.get(c["symbol"]) or 0))
        limit = op*D("1.01")
        lot,tick = c["lot"],D(str(c["tick"]))
        n = 0
        if not eligible(c,plan):
            action = "Фильтр"
        elif issuer in occupied:
            action = "Эмитент занят"
        elif len(occupied)>=plan.slots:
            action = "Все места заняты"
        elif counts[sector]>=plan.sector:
            action = "Лимит отрасли"
        elif not op:
            action = "Нет открытия"
        else:
            n = min(int(cash/(limit*D("1.004"))),int(capital*plan.weight/100/limit),
                    int(capital*D(".01")/(limit*D(".04")+tick)),int(c["previous"])//10)//lot*lot
            if n<=0:
                action = "Бюджет или лот"
            else:
                occupied.add(issuer)
                counts[sector] += 1
                cash -= n*limit*D("1.004")
                action = "Заявка"
        batch.append((c,op,n,action))
    return batch


def fill(c,op,n,bar,tariff):
    if bar is None:
        return None
    if bar[0]!="11:00" or n<=0:
        raise ValueError("Ошибка времени или объёма")
    buy = c["side"]>0
    ceiling = op*D("1.01")
    part = slice_order(bar,n,c["lot"],D(str(c["tick"])),policy(tariff,buy),buy,ceiling)
    if not part or not op*D(".99")<=part["price"]<=ceiling:
        return None
    return dict(c,px=float(part["price"]),quantity=part["quantity"],fee=float(part["fee"]))


def position(c,path,method,index,ongoing=False):
    m = exit_rule(method,c["side"])
    if m in ("even","regime"):
        return simulate(c,path,m,index,ongoing=ongoing)
    rule = Reversal(c,m,index)
    tape = {}
    result = evaluate(c,path,"pct","base",on_close=rule.close,journal=tape)
    if not result:
        if not ongoing:
            raise ValueError("Открытая позиция "+c["id"])
        result = dict(net=tape["marks"][-1],exit=None,reason="Открыта",marks=tape["marks"],
                      rights=tape["rights"],last=tape["stop"],pending=tape["pending"],
                      remaining=tape["open_qty"])
    return dict(result,events=rule.events,fills=tape["fills"])


class Simulation:
    """Кеш привязан к одной ленте и одному календарю, без доступа из сортировки."""
    def __init__(self,days,streams,index,ongoing=False):
        self.days = days
        self.streams = streams
        self.index = index
        self.ongoing = ongoing
        self.paths = {}
        self.results = {}

    def trade(self,c,method,tariff):
        k = c["id"],tariff
        if k not in self.paths:
            self.paths[k] = prepare_path(c,self.days,self.streams[c["symbol"]],tariff=tariff)
        key = (*k,c["px"],c["quantity"],c["fee"],exit_rule(method,c["side"]))
        if key not in self.results:
            self.results[key] = position(c,self.paths[k],method,self.index,self.ongoing)
        return self.results[key]


class FeeShortfall(ValueError):
    def __init__(self,day,free,due):
        self.day = day
        self.shortage = round(-free,2)
        self.overdue = round(sum(v for k,v in due.items() if k<=day),2)
        super().__init__(f"Недостаточно денег на абонентскую плату {day}")


def receive(due,day):
    """Расчёт мог пройти в день без торгов акциями. Забираем один раз до новых заявок."""
    return sum((due.pop(d) for d in sorted(due) if d<=day),0.)


def account(sim,cases,days,plan,tariff="investor",*,legacy_dates=False):
    """Позиции, выходящие сегодня, ещё занимают места в момент подачи заявок."""
    orders = defaultdict(list)
    for c in cases:
        orders[c["start"]].append(c)
    settlement = settlements(days)
    free = nav = 100000.
    held, due = {}, defaultdict(float)
    monthly = set()
    pending_rights = closed_net = plan_fees = 0.
    accepted = rejected = closed = 0
    ledger, curve, decisions, trades = [], [], [], []
    for day in days:
        received = due.pop(day,0.) if legacy_dates else receive(due,day)
        free += received
        start_nav = nav
        opening = {c["symbol"]:next((r[1] for r in sim.streams[c["symbol"]].get(day,{}).get("bars",())
                                    if r[0]=="10:00"),None) for c in orders[day]}
        fee_buffer = 299 if tariff=="trader" and day[:7] not in monthly else 0
        batch = queue(orders[day],plan,held,start_nav,max(0.,free-fee_buffer),opening)
        for priority,(c,op,n,reason) in enumerate(batch,1):
            order = None
            if n:
                bar = next((r for r in sim.streams[c["symbol"]][day]["bars"] if r[0]=="11:00"),None)
                order = fill(c,op,n,bar,tariff)
                reason = "Вход" if order else "Нет исполнения"
            decisions.append(dict(day=day,id=c["id"],rank=priority,score=round(c["scores"][plan.rank],8),
                nav=start_nav,opening=float(op),requested=n,action=reason,qty=order["quantity"] if order else 0))
            if not order:
                rejected += 1
                continue
            qty = order["quantity"]
            if (qty>n or qty%c["lot"] or qty*order["px"]>start_nav*plan.weight/100+.001 or
                    qty*(order["px"]*.04+c["tick"])>start_nav*.01+.001):
                raise ValueError("Превышен размер позиции")
            out = sim.trade(order,plan.exit,tariff)
            issuer = c["issuer"]
            reserve = round(order["px"]*order["quantity"]+order["fee"],6)
            held[issuer] = dict(order=order,result=out,reserve=reserve,age=0)
            free -= reserve
            accepted += 1
        sectors = defaultdict(float)
        for pos in held.values():
            q = pos["order"]
            sectors[q["sector"]] += q["px"]*q["quantity"]
        industry = max(sectors.values(),default=0.)/start_nav*100
        if (len(held)>plan.slots or free<-.01 or
                max(Counter(p["order"]["sector"] for p in held.values()).values(),default=0)>plan.sector):
            raise ValueError("Нарушен лимит до выхода")
        exposure = active_net = reserved = 0.
        for issuer,pos in list(held.items()):
            q,trade,i = pos["order"],pos["result"],pos["age"]
            pos["age"] += 1
            if tariff=="trader" and day[:7] not in monthly and (
                    q["start"]==day or any(e[0][:10]==day for e in trade["fills"])):
                monthly.add(day[:7])
                plan_fees += 299
                free -= 299
                if free < -.01:
                    raise FeeShortfall(day,free,due)
            if trade["exit"] and trade["exit"][:10]==day:
                if i+1!=len(trade["marks"]):
                    raise ValueError("Несовпадение календаря")
                release = pos["reserve"]+trade["net"]-max(0.,trade["rights"])
                due[settlement[day]] += release
                pending_rights += max(0.,trade["rights"])
                closed_net += trade["net"]
                closed += 1
                del held[issuer]
                if sum(row[1] for row in trade['fills'])!=q['quantity']:
                    raise ValueError('Несовпадение исполнений')
                trades.append(dict(id=q["id"],entry=q["start"],sector=q["sector"],owner=q["owner"],
                        state=q["scores"]["state"],exit=trade["exit"],side=q["side"],
                        price=q["px"],qty=q["quantity"],end=trade["price"],reason=trade["reason"],
                        net=trade["net"],r=trade["r"],sl=trade["sl"],last=trade["last"],fee=trade["fee"],
                        borrow=trade["borrow"],rights=trade["rights"],release=settlement[day]))
            else:
                active_net += trade["marks"][i]
                exposure += q["px"]*q["quantity"]
                reserved += pos["reserve"]
        nav = round(100000+closed_net+active_net-plan_fees,5)
        if (len(held)>plan.slots or free < -.01 or nav<=0 or not isclose(nav,
                free+sum(due.values())+pending_rights+reserved+active_net,abs_tol=.001)):
            raise ValueError(f"Не сходится капитал {day} {plan} {tariff} {free=} {nav=} {reserved=} {due=}")
        curve.append(nav)
        ledger.append(dict(day=day,industry=round(industry,5),used=round(sum(sectors.values())/start_nav*100,5),nav=round(nav,2),cash=round(free,2),received=round(received,2),
                due=round(sum(due.values()),2),rights=round(pending_rights,2),locked=round(reserved,2),
                opened=len(held),gross=round(exposure,2),floating=round(active_net,2),
                fees=plan_fees))
    if (not sim.ongoing and held) or accepted+rejected!=len(cases):
        raise ValueError("Незавершённый счёт")
    peak,dd = 100000.,0.
    for equity in curve:
        peak = max(peak,equity)
        dd = max(dd,1-equity/peak)
    return dict(nav=round(nav,2),pct=round((nav-100000)/1000,5),dd=round(100*dd,5),
                accepted=accepted,rejected=rejected,closed=closed,monthly=plan_fees,
                curve=curve,ledger=ledger,decisions=decisions,trades=trades,active=list(held.values()))
