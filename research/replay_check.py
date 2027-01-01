"""H13. Разделение качества исполнения и результата очереди портфеля."""
from collections import defaultdict
from decimal import Decimal as D
from statistics import fmean

from backtesting.replay_minutes import replay
from backtesting.structure import execute,friction
from backtesting.transition import captured
from research.adapt_study import audit,extended
from risk.shorts import policy


def compare_order(c,b,minutes,fee):
    """Одна и та же заявка, один размер, одна попытка в 11:00."""
    s,d = c["symbol"],c["start"]
    if b["trigger"] is not None:
        raise ValueError("Нужна обычная заявка H9")
    hs = minutes.market.tape[s][d]["bars"]
    ms = minutes.get(s,d)
    info = dict(id=c["id"],symbol=s,day=d,owner=c["owner"],side=c["side"],
                requested=b["n"],sl=b["sl"],low=b["lo"],high=b["hi"])
    for key,bars in (("hour",hs),("minute",ms)):
        order,reason,_ = execute(c,b,bars,fee)
        bar = next((r for r in bars if r[0]=="11:00"),None)
        if not order and bar and reason=="Вне цены или объёма":
            px,_ = friction(bar[1],c["tick"],c["lot"],fee,c["side"]>0)
            enough = D(str(bar[4]))*policy(fee,c["side"]>0).participation_pct >= 100*c["lot"]
            reason = ("Нет целого лота" if not enough else "Вне коридора" if not b["lo"]<=px<=b["hi"]
                      else "Вне диапазона свечи")
        info[key] = reason if bar else "Нет свечи 11:00"
        info[key+"_qty"] = order["quantity"] if order else 0
        info[key+"_px"] = order["px"] if order else None
        info[key+"_volume"] = bar[-1] if bar else None
    info["different"] = bool(info["hour_qty"])!=bool(info["minute_qty"])
    return info


def compare_exit(tape,a,fee):
    by_id = {t["id"]:t for t in a["trades"]}
    for uid,(c,base) in tape.filled.items():
        ref = by_id[uid]
        for mode in ("base","fixed","cost","half"):
            outcome = base if mode=="base" else replay(c,fee,tape,tape.minutes,{},mode)
            change = round(outcome["net"]-ref["net"],5)
            yield dict(id=uid,method=mode,symbol=c["symbol"],entry=ref["entry"],owner=c["owner"],
                side=c["side"],price=c["px"],qty=c["quantity"],budget=ref["budget"],risk=c["risk"],
                exit_price=outcome["price"],delta=change,steps=len(outcome["changes"])-1,
                **{k:outcome[k] for k in ("exit","net","reason","sl","last","touch","peak","mfe","mae","r","drag")})


def grouped(rows):
    groups = defaultdict(list)
    for item in rows:
        for key in ("both","long" if item["side"]>0 else "short",item["owner"]):
            groups[item["method"],key].append(item)
    for (method,key),items in sorted(groups.items()):
        yield dict(method=method,group=key,n=len(items),net=round(sum(t["net"] for t in items),2),
                 better=sum(t["delta"]>0 for t in items),worse=sum(t["delta"]<0 for t in items),
                 delta=round(sum(t["delta"] for t in items),2),avg_r=round(fmean(t["r"] for t in items),5),
                 over=sum(t["net"]<-t["budget"] for t in items),**{"capture":captured(items)["capture"]})


def summary(tape,a):
    audit("H13",a)
    tx = a["trades"]
    stats = dict(extended(a),**captured(tx),closed_turns=len(tape.log),flips=sum("reverse_net" in t for t in tape.log))
    exceeded = [t for t in tx if t["over_budget"]>.00001]
    stats.update(over=len(exceeded),excess=round(sum(t["over_budget"] for t in exceeded),2),
        parts=sum(t["parts"]>1 for t in tx),overnight=sum(t["touch"]!="" and
            t["touch"][:10]<t["first_fill"][:10] for t in tx),
        loss_sl=round(sum(t["drag"] or 0 for t in tx),2))
    return stats


def after_exit(t,calendar,number,stream):
    """Диагностика после фиксации результата. Не участвует в отборе или исполнении."""
    d = t["exit"][:10]
    start = number[d]+1
    days = calendar[start:start+5]
    side = t["side"]
    unit = abs(t["price"]-t["sl"])
    out = dict(id=t["id"],symbol=t["symbol"],entry=t["entry"],exit=t["exit"],side=side,owner=t["owner"],
        reason=t["reason"],exit_price=t["exit_price"],unit=round(unit,8),net=t["net"],
        mfe=t["mfe"],taken=t["taken"],gross=t["gross"],qty=t["qty"],
        giveback=round(max(0,t["mfe"]-max(0,t["taken"]))*t["qty"],5),
        initial=t["risk"],budget=t["budget"],over_risk=t["over_risk"],over_budget=t["over_budget"],
        costs=round(t["fee"]+t["borrow"]-t["rights"],5),first="",known="")
    if len(days)<5:
        return dict(out,status="Край истории")
    if any(not stream.get(k,{}).get("member") or not stream[k]["bars"] for k in days):
        return dict(out,status="Выбытие или разрыв")
    if any(stream[k]["factor"]!=stream[t["entry"][:10]]["factor"] or stream[k]["rights"] for k in [d,*days]):
        return dict(out,status="Масштаб или корпоративные права")
    values = [(stream[k]["close"]-t["exit_price"])*side/unit for k in days]
    out.update(status="Проверено",end=days[-1],at5=round(values[-1],6),best=round(max(values),6),
               worst=round(min(values),6),first="Внутри 1 R")
    for k,v in zip(days,values,strict=True):
        if abs(v)>=1-1e-9:
            out.update(first="По позиции" if v>0 else "Против",known=k)
            break
    return out


def validate_dense(a,b):
    def stripped(trades):
        return [{k:v for k,v in t.items() if k not in ("skipped","expanded")} for t in trades]
    if (stripped(a["trades"])!=stripped(b["trades"]) or any(a[k]!=b[k] for k in
            ("changes","decisions","curve","ledger"))):
        raise ValueError("Ускоренная проверка изменила сделку")
