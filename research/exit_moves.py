"""Движение цены во время фактического владения каждой частью позиции."""
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from decimal import Decimal as D
from statistics import median


def proportion(n,d):
    return round(100*float(n/d),4) if d else None


def dist(side,entry,close,lo,hi):
    if side not in (1,-1) or not 0<lo<=min(entry,close)<=max(entry,close)<=hi:
        raise ValueError("Не согласованы цены исполнения и границы")
    return (side*(close-entry),side*((hi if side>0 else lo)-entry),
            side*(entry-(lo if side>0 else hi)))


class Minutes:
    """Внутри периода берём только полные минуты. Границы формируют отдельный сценарий."""
    def __init__(self,tape,main):
        self.tape=tape
        self.main=sorted(main)
        self.cache={}

    def bounds(self,s,first,last,entry,close):
        if first>=last:
            raise ValueError("Неверный порядок исполнений")
        low,high=sorted([(entry,first),(close,last)])
        ext_low,ext_high=low[0],high[0]
        count=0
        for day in self.main[bisect_left(self.main,first[:10]):bisect_right(self.main,last[:10])]:
            a=first[11:] if day==first[:10] else ""
            b=last[11:] if day==last[:10] else "99:99"
            key=(s,day,a,b)
            if key not in self.cache:
                rows=self.tape.rows(s,day)
                inner=[r for r in rows if a<r[0]<b] if a or b!="99:99" else rows
                edges={r[0]:r for r in rows if r[0] in (a,b)}
                if (a and a not in edges) or (b!="99:99" and b not in edges):
                    raise ValueError("Нет исполнения в минутах")
                pair=[]
                for n,func in ((3,min),(2,max)):
                    if inner:
                        r=func(inner,key=lambda q:q[n])
                        pair.append((D(str(r[n])),day+" "+r[0]))
                self.cache[key]=(pair,len(inner),list(edges.values()))
            pair,n,edges=self.cache[key]
            count+=n
            if pair:
                low=min(low,pair[0])
                if pair[1][0]>high[0] or pair[1][0]==high[0] and pair[1][1]<high[1]:
                    high=pair[1]
            for row in edges:
                ext_low=min(ext_low,D(str(row[3])))
                ext_high=max(ext_high,D(str(row[2])))
        return low,high,min(low[0],ext_low),max(high[0],ext_high),count

    def measure(self,item,events):
        if item["remaining"]:
            return None
        fifo=deque()
        side=item["side"]
        n=item["qty"]
        cost=sale=potential=upper=adverse=initial=D(0)
        maximum=minimum=None
        partial=False
        chunks=[]
        for stamp,e in events:
            price=D(str(e["price"]))
            qty=e["quantity"]
            if e["kind"]=="entry":
                fifo.append([stamp,qty,price])
                cost+=price*qty
                initial+=(price-D(str(e["stop"])))*side*qty
                continue
            sale+=price*qty
            partial|=e["reason"]=="Часть"
            while qty:
                start,amount,entry=fifo[0]
                shares=min(amount,qty)
                lo,hi,wlo,whi,minutes=self.bounds(item["symbol"],start,stamp,entry,price)
                move,mfe,mae=dist(side,entry,price,lo[0],hi[0])
                potential+=shares*mfe
                upper+=shares*dist(side,entry,price,wlo,whi)[1]
                adverse+=shares*mae
                if not maximum or maximum[0]<hi[0]:
                    maximum=hi
                if not minimum or minimum[0]>lo[0]:
                    minimum=lo
                chunks.append(dict(start=start,end=stamp,qty=shares,buy=float(entry),sell=float(price),
                    high=float(hi[0]),low=float(lo[0]),favorable=float(mfe),adverse=float(mae),
                    move=float(move),minutes=minutes,reason=e["reason"]))
                qty-=shares
                fifo[0][1]-=shares
                if not fifo[0][1]:
                    fifo.popleft()
        if fifo or not n:
            raise ValueError("Остаток позиции")
        best=maximum if side>0 else minimum
        gross=(sale-cost)*side
        if gross>potential or upper<potential:
            raise ArithmeticError("Неверный доступный ход")
        def val(v):
            return round(float(v),8)
        return dict(key=item["key"],source=item["source"],symbol=item["symbol"],model=item["model"],
            side=side,start=item["entry"],end=item["last_fill"],quantity=n,entry=val(cost/n),exit=val(sale/n),
            high=val(maximum[0]),low=val(minimum[0]),best=val(best[0]),best_at=best[1],
            move=val(gross/n),mfe=val(potential/n),mae=val(adverse/n),upper=val(upper/n),
            peak_cash=val(potential),gross=val(gross),back=val((potential-gross)/n),
            capture=proportion(gross,potential),max_pct=proportion(potential,cost),
            realized_pct=proportion(gross,cost),initial=val(initial/n),reason=item["reason"],
            partial=partial,net=val(item["pnl"]),fees=val(item["fees"]),borrow=val(item["borrow"]),
            rights=val(item["dividend"]),parts=chunks)

    def all(self,positions,days):
        events=defaultdict(list)
        for r in days:
            for e in r["events"]:
                if e["kind"] in ("entry","exit"):
                    events[e["source"]].append((r["day"]+" "+e["time"],e))
        return [self.measure(item,events[item["source"]]) for item in positions if not item["remaining"]]


def summary(trades):
    wins=[x for x in trades if x["gross"]>0]
    peaked=[x for x in trades if x["peak_cash"]>0]
    full=[x for x in trades if x["initial"]>0 and x["mfe"]>=x["initial"]]
    def cash(items,k):
        return round(sum(x[k] for x in items),5)
    peak=cash(trades,"peak_cash")
    gross=cash(trades,"gross")
    return dict(n=len(trades),wins=len(wins),positive=len(peaked),
        peak=peak,gross=gross,net=cash(trades,"net"),back=round(peak-gross,5),
        capture=proportion(gross,peak),win_capture=proportion(cash(wins,"gross"),cash(wins,"peak_cash")),
        roundtrip=sum(x["gross"]<=0 for x in peaked),one_r=len(full),
        gave_r=sum(x["gross"]<=0 for x in full),lost=sum(x["net"]<0 for x in trades),
        stops=sum(x["reason"]=="Защита" for x in trades),
        median_mfe=round(median(x["max_pct"] for x in trades),4) if trades else None,
        median_move=round(median(x["realized_pct"] for x in trades),4) if trades else None,
        upper=round(sum(x["upper"]*x["quantity"] for x in trades),4))
