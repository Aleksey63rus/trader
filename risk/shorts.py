"""Исследовательские ограничения и расходы заёмной позиции."""
from calendar import isleap
from dataclasses import dataclass
from datetime import date
from decimal import Decimal as D
from functools import lru_cache

from risk.sizing import ZERO,grid,money,price_for,charge,lots_within,capacity
from research.short_plan import COSTS
from research.m5_seven_protocol import POLICY
from risk.targets import FAMILY as STANDARD

# У нового шорта тот же бюджет тренда, рабочий перечень стратегий не расширяется.
FAMILY = {**STANDARD, "pullback":"trend", "pa_turn":"trend"}


def allowed(day,time,case="base"):
    if case=="block22" and day[:4]=="2022":
        return False
    return not ("2022-02-24T11:00" <= day+"T"+time < "2022-06-01T00:00")


@lru_cache(maxsize=8192)
def fraction(first,last):
    a,b = map(date.fromisoformat,(first,last))
    if a>b:
        raise ValueError("Период займа обращён")
    part=ZERO
    while a<b:
        until=min(b,date(a.year+1,1,1))
        part+=D((until-a).days)/(366 if isleap(a.year) else 365)
        a=until
    return part


def borrow(amount,annual,first,last):
    if amount<0 or annual<0:
        raise ValueError("Сумма и ставка должны быть неотрицательными")
    return money(amount*annual*fraction(first,last)/100)


@lru_cache(maxsize=16)
def policy(tariff,buy):
    return POLICY["base"].model_copy(update={"commission_pct":D(COSTS[tariff][0 if buy else 1])})


def total(px,qty,lot,tariff,buy):
    if qty<=0 or qty%lot:
        raise ValueError("Нужны целые лоты")
    fee=charge(px,lot,policy(tariff,buy))*(qty//lot)
    return money(px*qty)+(fee if buy else -fee),fee


@dataclass
class Holding:
    symbol: str
    side: int
    model: str
    source: str
    stop: D
    mark: D
    lot: int
    tick: D
    sector: str
    quantity: int = 0
    basis: D = ZERO
    stale: bool = False

    @property
    def value(self):
        return money(self.mark*self.quantity)

    def risk(self,tariff):
        short=self.side<0
        base=max(self.mark,self.stop) if short else min(self.mark,self.stop)
        px=price_for(base,self.tick,policy(tariff,short),buy=short)
        amt,_=total(px,self.quantity,self.lot,tariff,short)
        if short:
            return max(ZERO,amt-min(self.value,self.basis))
        return max(ZERO,max(self.value,self.basis)-amt)


def bounds(q,side):
    low=grid(q.open*D(".995"),q.tick)
    high=grid(q.open*D("1.005"),q.tick)
    if side<0:
        return price_for(low,q.tick,POLICY["base"]),price_for(high,q.tick,POLICY["base"])
    return q.tick,price_for(high,q.tick,POLICY["base"],buy=True)


def terms(q,side,stop,tariff):
    lo,hi=bounds(q,side)
    buy=side>0
    entry=hi if buy else lo
    amount=total(entry,q.lot,q.lot,tariff,buy)[0]
    out=price_for(stop,q.tick,policy(tariff,not buy),buy=not buy)
    escape=total(out,q.lot,q.lot,tariff,not buy)[0]
    risk=side*(amount-escape)
    if risk<=0 or lo<=0 or out<=0:
        raise ValueError("Неверная цена риска")
    return lo,hi,amount,risk


def limits(*,q,side,model,stop,tariff,book,nav,available,spent,share,level,sizing,reserved=ZERO,factor=D(1)):
    """Свободные деньги уже очищены от обеспечения, встречной выручки и прав."""
    lo,hi,cost,unit=terms(q,side,stop,tariff)
    # Для ещё не исполненных заявок учитываем верхнюю границу цены, включая
    # уже занятый тем же утром резерв на другие бумаги.
    taken=max(reserved,sum(p.value for p in book.values() if p.side<0))
    same=sum(p.value for p in book.values() if p.sector==q.sector)
    risk=sum(p.risk(tariff) for p in book.values())
    family=sum(p.risk(tariff) for p in book.values() if FAMILY[model]==FAMILY[p.model])
    # При шорте нижний предел даёт наибольший риск, верхний — максимальный номинал.
    nominal=money(hi*q.lot) if side<0 else cost
    room={"Объём":capacity(q,POLICY["base"])//q.lot}
    if side<0:
        collateral=nominal/D(level)+charge(hi,q.lot,policy(tariff,False))
        room["Обеспечение"]=lots_within(available,collateral)
        room["Плечо"]=lots_within(level*nav-taken,nominal)
    else:
        room["Деньги"]=lots_within(available,nominal)
    if side<0 and sizing=="capacity":
        room["Треть лимита" if factor==1 else "Шестая лимита"]=lots_within(nav*level*factor/3,nominal)
    else:
        room["Риск сделки"]=lots_within(nav*D(".01")*factor,unit)
        room["Риск портфеля"]=lots_within(nav*D(".03")-risk,unit)
        room["Семейство"]=lots_within(nav*D(".03")*share-family,unit)
        room["Эмитент"]=lots_within(nav*D(".20"),nominal)
        room["Отрасль"]=lots_within(nav*D(".40")-same,nominal)
        room["Связанные бумаги"]=lots_within(nav*D(".30")-same,nominal)
        room["Оборот"]=lots_within(spent,nominal)
    lots=min(room.values())
    return dict(qty=lots*q.lot,low=lo,high=hi,lot_cost=cost,risk=unit*lots,nominal=nominal*lots,
                reason=", ".join(k for k,v in room.items() if v==lots))
