"""H6. Один вход и последовательный счёт с освобождением капитала после расчётов."""
from collections import defaultdict
from decimal import Decimal as D
from math import isclose

from backtesting.adaptive_exit import evaluate, prepare_path
from backtesting.continuity import slice_order
from market_data.continuity import settlements
from risk.shorts import policy
from trend_models.management import Management, ORIGINAL


def simulate(case, path, method, index, *, detail=False, trained=None, ongoing=False):
    rule = Management(case,method,index)
    mode = method if method in ORIGINAL else trained if method=="trained" else "base"
    if not mode:
        raise ValueError("Нет решения H5-A")
    journal = {}
    result = evaluate(case,path,"pct",mode,
        on_close=rule.close if rule.switch or method in ("guard","even") else None,
        on_hour=rule.hour if rule.switch or method=="even" else None,
        journal=journal)
    if result is None:
        if not ongoing:
            raise ValueError("Неполное исполнение "+case["id"]+" "+method)
        result = dict(net=journal["marks"][-1],exit=None,reason="Открыта",
                      marks=journal["marks"],rights=journal["rights"],last=journal["stop"],
                      pending=journal["pending"],remaining=journal["open_qty"])
    result["fills"] = journal["fills"]
    if detail:
        result.update(protection=journal["protection"],events=rule.events,crossings=rule.crossings)
    return result


def sized(case, stream, previous, nav, cash, tariff):
    """Объём по цене 10Ч и ранее известному объёму. Затем отдельная проверка 11Ч."""
    bars = stream[case["start"]]["bars"]
    opening = next((row[1] for row in bars if row[0]=="10:00"),None)
    execution = next((row for row in bars if row[0]=="11:00"),None)
    if not opening or execution is None:
        return None, "Нет 10Ч или 11Ч"
    op = D(str(opening))
    limit = op * D("1.01")
    lot, tick = case["lot"], D(str(case["tick"]))
    capital = D(str(nav))
    q = min(int(D(str(cash))/(limit*D("1.004"))), int(capital*D(".20")/limit),
            int(capital*D(".01")/(limit*D(".04")+tick)), int(previous)//10)//lot*lot
    if q<=0:
        return None, "Бюджет или лот"
    buy = case["side"]>0
    part = slice_order(execution,q,lot,tick,policy(tariff,buy),buy,limit)
    if not part or not op*D(".99")<=part["price"]<=limit:
        return None, "Нет исполнения"
    px,quantity,fee = float(part["price"]),part["quantity"],float(part["fee"])
    if (px*quantity > .2*nav+.001 or (px*.04+float(tick))*quantity > .01*nav+.001
            or px*quantity+fee > cash+.001):
        raise ValueError("Нарушен резерв")
    return dict(case,px=px,quantity=quantity,fee=fee), "Вход"


def account(cases, days, streams, index, volumes, method, tariff="investor", *,
            trained=None, ongoing=False, keep=False):
    """Внешний календарь решений. Полные траектории раскрываются счёту день за днём."""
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
        received = due.pop(day,0.)
        free += received
        start_nav = nav
        for c in sorted(orders[day],key=lambda item:item["symbol"]):
            issuer = c["issuer"]
            order = None
            if issuer in held:
                reason = "Эмитент занят"
            elif len(held)>=3:
                reason = "Все места заняты"
            else:
                stream = streams[c["symbol"]]
                order,reason = sized(c,stream,volumes[c["id"]],start_nav,free,tariff)
            if keep:
                decisions.append(dict(day=day,id=c["id"],side=c["side"],nav=start_nav,
                    cash=round(free,2),action=reason,qty=order["quantity"] if order else 0))
            if not order:
                rejected += 1
                continue
            path = prepare_path(order,days,stream,tariff=tariff)
            rule = trained[c["id"]] if method=="trained" else None
            out = simulate(order,path,method,index,trained=rule,ongoing=ongoing,detail=ongoing)
            reserve = round(order["px"]*order["quantity"]+order["fee"],6)
            held[issuer] = dict(order=order,result=out,reserve=reserve,age=0)
            free -= reserve
            accepted += 1
        exposure = active_net = reserved = 0.
        for issuer,pos in list(held.items()):
            q,trade,i = pos["order"],pos["result"],pos["age"]
            pos["age"] += 1
            if tariff=="trader" and day[:7] not in monthly and (
                    q["start"]==day or any(e[0][:10]==day for e in trade["fills"])):
                monthly.add(day[:7])
                plan_fees += 299
                free -= 299
            if trade["exit"] and trade["exit"][:10]==day:
                if i+1!=len(trade["marks"]):
                    raise ValueError("Несовпадение календаря")
                release = pos["reserve"]+trade["net"]-max(0.,trade["rights"])
                due[settlement[day]] += release
                pending_rights += max(0.,trade["rights"])
                closed_net += trade["net"]
                closed += 1
                del held[issuer]
                if keep:
                    trades.append(dict(id=q["id"],entry=q["start"],exit=trade["exit"],side=q["side"],
                        price=q["px"],qty=q["quantity"],end=trade["price"],reason=trade["reason"],
                        net=trade["net"],r=trade["r"],sl=trade["sl"],last=trade["last"],fee=trade["fee"],
                        borrow=trade["borrow"],rights=trade["rights"],release=settlement[day]))
            else:
                active_net += trade["marks"][i]
                exposure += q["px"]*q["quantity"]
                reserved += pos["reserve"]
        nav = round(100000+closed_net+active_net-plan_fees,5)
        if (len(held)>3 or free < -.01 or nav<=0 or not isclose(nav,
                free+sum(due.values())+pending_rights+reserved+active_net,abs_tol=.001)):
            raise ValueError("Не сходится капитал "+day)
        curve.append(nav)
        if keep:
            ledger.append(dict(day=day,nav=round(nav,2),cash=round(free,2),received=round(received,2),
                due=round(sum(due.values()),2),rights=round(pending_rights,2),locked=round(reserved,2),
                opened=len(held),gross=round(exposure,2),floating=round(active_net,2),
                fees=plan_fees))
    if (not ongoing and held) or accepted+rejected!=len(cases):
        raise ValueError("Незавершённый счёт")
    peak,dd = 100000.,0.
    for equity in curve:
        peak = max(peak,equity)
        dd = max(dd,1-equity/peak)
    return dict(nav=round(nav,2),pct=round((nav-100000)/1000,5),dd=round(100*dd,5),
                accepted=accepted,rejected=rejected,closed=closed,monthly=plan_fees,
                curve=curve,ledger=ledger,decisions=decisions,trades=trades,active=list(held.values()))
