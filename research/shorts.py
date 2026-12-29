"""Проверка учёта заёмных акций по исполнениям и воспроизводимый журнал."""
from collections import Counter
from contextlib import ExitStack
from datetime import date,timedelta
from decimal import Decimal as D
from calendar import isleap
from functools import lru_cache
import json
import sys
import zlib

from backtesting.borrow import Venue,simulate
from backtesting.continuity import CASH,Tape
from backtesting.pilot_metrics import drawdown,plain,rounding
from market_data.m5_terms import conditions
from market_data.snapshots import digest,encode
from research.blend import saved as long_saved
from research.blend_plan import Trial
from research.short_plan import (COSTS,HOME,VERSION,SOURCE,PERIODS,group,
                                  spec,register,grid,source,attempt,audit,previous)
from research.m1 import save
from risk.sizing import ZERO,money,price_for,charge
from risk.shorts import policy,allowed


@lru_cache(maxsize=8192)
def check_span(first,last):
    a,b=date.fromisoformat(first),date.fromisoformat(last)
    return sum((D(1)/(366 if isleap((a+timedelta(days=i)).year) else 365)
                for i in range((b-a).days)),ZERO)


def verify(venue,tape,t,curve,*,entry_check=None,terms_at=conditions):
    # Потоки по знаку бумаги. Заёмная выручка идёт в пассив, без повторного расхода.
    positions,opened,marks={},{},{}
    longs,shorts=ZERO,ZERO
    carry,comp,rights,fixed,fees,slip=(ZERO,)*6
    paid=set()
    counts=Counter()
    deals=[]
    last=None
    control=None
    if t.tariff=="m4":
        control=long_saved(digest(previous()),Trial(t.period,t.model,t.mode))
    for i,((day,prices,session),row) in enumerate(zip(venue.schedule(t),curve,strict=True)):
        if row["day"]!=day or len(row["shares"])>3:
            raise ArithmeticError("Даты или места")
        if control is not None and (D(control[i]["equity"])!=row["equity"] or
                                    control[i]["shares"]!=row["shares"]):
            raise ValueError("Расхождение с принятым расчётом "+day)
        expected={ref:money(abs(positions[p.symbol])*p.per_share) for ref,p in session.dividends.items()
                  if p.symbol in positions}
        owed={s:money(marks[s]*abs(n)*t.rate/100*check_span(last,day)) for s,n in positions.items() if n<0}
        used=Counter()
        plans={}
        charges=ZERO
        for event in row["events"]:
            k,s,side=event["kind"],event["symbol"],event["side"]
            if k=="order":
                if s in plans or s in positions:
                    raise ValueError("Повтор входа")
                plans[s]=event
                if side<0 and event["qty"]:
                    if not allowed(day,event["time"],t.case) or event["reserved"]>event["nav"]*t.leverage:
                        raise ValueError("Нарушен лимит шорта")
                if side<0 and event["reason"]=="Запрет":
                    counts["ban"]+=1
                counts["blocked"]+=event["qty"]==0
                continue
            if k=="expired":
                counts["expired"]+=1
                continue
            amount=event["amount"]
            if k=="monthly":
                charges+=amount
                continue
            if k=="borrow":
                if amount!=owed.pop(s):
                    raise ArithmeticError("Стоимость займа")
                carry+=amount
                shorts-=amount
                opened[s]["borrow"]+=amount
                continue
            if k=="dividend":
                if amount!=expected.pop(event["reference"]):
                    raise ArithmeticError("Компенсация")
                if side<0:
                    comp+=amount
                    shorts-=amount
                    opened[s]["compensation"]+=amount
                else:
                    rights+=amount
                    longs+=amount
                continue
            if k not in ("entry","exit") or (side<0 and t.side=="long") or (side>0 and t.side=="short"):
                raise ValueError("Неизвестное движение")
            entry=k=="entry"
            buy=entry==(side>0)
            price,qty,stamp=event["price"],event["quantity"],event["time"]
            bar=next(b for b in tape.rows(s,day) if b[0]==stamp)
            lot,tick=terms_at(s,day)
            used[s,stamp]+=qty
            pol=policy(t.tariff,buy)
            if (qty<=0 or qty%lot or used[s,stamp]*10>bar[4] or price!=price_for(D(str(bar[1])),tick,pol,buy=buy)
                or not D(str(bar[3]))<=price<=D(str(bar[2]))):
                raise ArithmeticError("Объём или цена")
            fee=charge(price,lot,pol)*(qty//lot)
            sign=1 if buy else -1
            if fee!=event["fee"] or amount!=money(price*qty)+sign*fee:
                raise ArithmeticError("Комиссия")
            fees+=fee
            slip+=money(abs(D(str(bar[1]))-price)*qty)
            if entry:
                order=plans[s]
                legal = entry_check(day,order,stamp) if entry_check else "10:01"<=stamp<="10:15"
                if (not legal or order["side"]!=side or
                    not order["low"]<=price<=order["high"] or (side<0 and not allowed(day,stamp,t.case))
                    or abs(positions.get(s,0))+qty>order["qty"]):
                    raise ArithmeticError("Вход вне разрешённых условий")
                if s not in positions:
                    counts["opened" if side<0 else "buys"]+=1
                    if side<0:
                        opened[s]=dict(symbol=s,source=event["source"],model=event["model"],opened=day,
                                       closed=None,quantity=0,proceeds=ZERO,cover=ZERO,fees=ZERO,borrow=ZERO,
                                       compensation=ZERO,residual=0,mark=ZERO,reason="Открыта")
            elif s not in positions or side*positions[s]<qty:
                raise ValueError("Закрытие превышает остаток")
            positions[s]=positions.get(s,0)+sign*qty
            if positions[s]!=event["held"]*side:
                raise ArithmeticError("Разные остатки акций")
            if side>0:
                longs-=sign*amount
            else:
                deal=opened[s]
                if deal["source"]!=event["source"]:
                    raise ArithmeticError("Смена владельца")
                shorts-=sign*amount
                deal["fees"]+=fee
                deal["proceeds" if entry else "cover"]+=money(price*qty)
                if entry:
                    deal["quantity"]+=qty
                if not positions[s]:
                    deal.update(closed=day,reason=event["reason"])
                    deals.append(opened.pop(s))
            if not positions[s]:
                del positions[s]
            counts["slices"]+=1
            counts["partial"]+=event["remaining"]>0
            counts["short_slices"]+=side<0
        if used and day[:7] not in paid:
            fixed+=D(COSTS[t.tariff][2])
            paid.add(day[:7])
            if charges!=D(COSTS[t.tariff][2]):
                raise ValueError("Месячная плата")
        elif charges:
            raise ValueError("Повторное списание")
        marks.update(prices)
        la=longs+sum(money(n*marks[s]) for s,n in positions.items() if n>0)
        sa=shorts+sum(money(n*marks[s]) for s,n in positions.items() if n<0)
        if (owed or expected or positions!=row["shares"] or la!=row["long_net"] or sa!=row["short_net"]
            or (carry,comp,rights,fixed,fees,slip)!=(row["carry"],row["compensation"],row["dividends"],
                    row["monthly"],row["fees"],row["slip"]) or CASH+la+sa-fixed!=row["equity"]):
            raise ArithmeticError("Проверка остатка "+day)
        last=day
    for s,deal in opened.items():
        deal.update(residual=-positions[s],mark=money(-positions[s]*marks[s]))
        deals.append(deal)
    for deal in deals:
        deal["net"]=deal["proceeds"]-deal["cover"]-deal["mark"]-deal["fees"]-deal["borrow"]-deal["compensation"]
    if len(deals)!=counts["opened"] or sum(d["net"] for d in deals)!=curve[-1]["short_net"]:
        raise ArithmeticError("Сумма коротких позиций")
    return counts,deals

def score(t,curve,counts,deals):
    final=curve[-1]
    exposure=[r["short"]/r["equity"] for r in curve[1:]]
    peak=max((e["reserved"]/e["nav"] for r in curve for e in r["events"] if "reserved" in e),default=ZERO)
    floor=next((x["day"] for x in curve if x["paused"]),None)
    closed=[d for d in deals if d["closed"]]
    gross=sum(d["proceeds"]-d["cover"]-d["mark"] for d in deals)
    return dict(period=t.period,model=t.name,tariff=t.tariff,side=t.side,leverage=t.leverage,sizing=t.sizing,
                scenario=t.case,rate=float(t.rate),reference=t.reference,days=len(curve)-1,first=curve[1]["day"],
                last=curve[-1]["day"],daily_proof=digest(plain(curve)),net_pct=rounding((final["equity"]/CASH-1)*100),
                **drawdown(curve),final=float(final["equity"]),first_pause=floor,
                closed=len(closed),winners=sum(d["net"]>0 for d in closed),end_short=len(deals)-len(closed),
                gross=float(gross),short_fee=float(sum(d["fees"] for d in deals)),
                actual_peak=rounding(max(exposure)),mean_load=rounding(sum(exposure)/len(exposure)),
                order_peak=rounding(peak),days_short=sum(bool(v) for v in exposure),
                excess_days=sum(v>t.leverage for v in exposure),margin_days=sum(r["margin_call"] for r in curve),
                force=sum(d["reason"]=="Обеспечение" for d in deals),
                paused_flat=sum(r["paused"] and not r["shares"] for r in curve),
                borrow=float(final["carry"]),income=float(final["dividends"]),friction=float(final["slip"]),
                **{k:float(final[k]) for k in ("long_net","short_net","monthly","compensation","fees")},
                **{k:counts[k] for k in ("opened","buys","slices","short_slices","partial","expired","blocked","ban")})


def path(key,t):
    return HOME/key/"runs"/(t.key.replace("/","_")+".z")


def saved(key,t):
    return json.loads(zlib.decompress(path(key,t).read_bytes()))


def load():
    key=digest(spec())
    report=json.loads((HOME/key/"study.json").read_bytes())
    if (report["registration"]!=key or report["admission"] or set(report["results"])!=set(spec()["trials"]) or
        report["source"]!=SOURCE):
        raise ValueError("Нет регистрации серии")
    return report


def run(repeat=False):
    key,streams=register()
    v=Venue(source())
    results={}
    (HOME/key/"runs").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            stream=streams[group(t)]
            try:
                curve=simulate(v,tape,t)
                counts,positions=verify(v,tape,t,curve)
                stats=score(t,curve,counts,positions)
                facts=dict(days=curve,deals=positions)
                raw=encode(plain(facts))
                if not repeat:
                    save(path(key,t),zlib.compress(raw,level=2))
                if zlib.decompress(path(key,t).read_bytes())!=raw:
                    raise ValueError("Расходится архив")
                if not repeat:
                    attempt(stream,t,stats)
                results[t.key]=stats
            except Exception as exc:
                print(t.key,flush=True)
                if not repeat:
                    attempt(stream,t,error=f"{type(exc).__name__} {exc}"[:1000])
                raise
            if len(results)%50==0:
                print(len(results),t.key,flush=True)
    failed,journal=audit(streams,results)
    data=dict(version=VERSION,source=SOURCE,registration=key,ledger=journal,admission=False,
              through=PERIODS["all"][1],results=results,failed=failed)
    if repeat:
        if digest(load())!=digest(data):
            raise ValueError("Повторный расчёт отличается")
    else:
        save(HOME/key/"study.json",encode(data))
    print(key,len(results),failed,journal)


if __name__=="__main__":
    run("--verify" in sys.argv)
