"""H10. Последовательная разметка ZigZag и возвратов без переноса в прошлое."""
from dataclasses import dataclass
from trend_models.price_action import REVERSALS,patterns


@dataclass(frozen=True)
class Node:
    index: int
    known: int
    sign: int  # максимум +1, минимум −1
    value: float


def confirm(rows,i,nodes,legs=7,deviation=3):
    """Меняется только состояние, видимое при закрытии i. Копии прошлых узлов неизменяемы."""
    wing = legs//2
    if wing<1 or deviation<=0:
        raise ValueError("Настройки ZigZag")
    if i<2*wing:
        return None
    j = i-wing
    mid = rows[j]
    left,right = rows[j-wing:j],rows[j+1:i+1]
    high = mid.high>max(q.high for q in left) and mid.high>=max(q.high for q in right)
    low = mid.low<min(q.low for q in left) and mid.low<=min(q.low for q in right)
    if low==high:
        return None
    point = Node(j,i,1 if high else -1,float(mid.high if high else mid.low))
    if nodes:
        last = nodes[-1]
        move = point.sign*(point.value-last.value)
        if point.sign==last.sign:
            if move<=0:
                return None
            nodes[-1] = point
            return point
        if 100*move+1e-9<deviation*last.value:
            return None
    nodes.append(point)
    return point


def direction(nodes):
    if len(nodes)<4:
        return 0,0,0
    change = {}
    for a,b in zip(nodes[-4:-2],nodes[-2:]):
        change[b.sign] = int(b.value>a.value)-int(b.value<a.value)
    h,l = change[1],change[-1]
    return h if h==l else 0,h,l


def scan(rows):
    """Сторона +1 ищет прежний минимум. Уровень фиксируется до прокола."""
    nodes,levels,waiting,retests = [],{1:[],-1:[]},{},{}
    extreme = lambda s,r:float(r.low if s>0 else r.high)
    for i,r in enumerate(rows):
        prior = direction(nodes)[0]
        marks = patterns(rows,i)
        pa = {s:[q.code for q in marks if q.side==s and q.code in (*REVERSALS,"force")] for s in (1,-1)}
        signals = []
        close = float(r.close)
        for s in (1,-1):
            x = extreme(s,r)
            def event(kind,node,start,low,trend,source=None):
                return dict(kind=kind,side=s,ref=node.value,ref_day=rows[node.index].time,
                            known=rows[node.known].time,breach=rows[start].time,lag=i-start+1,
                            extreme=low,before=trend,pa=pa[s],source=source or "",
                            confirmed=bool(pa[s]))
            if s in retests:
                parent,node,at = retests[s]
                if i-at>10 or s*(close-node.value)<=0:
                    del retests[s]
                elif s*(x-node.value)<=0:
                    test = event("test",node,at,x,parent["before"],rows[at].time)
                    test.update(confirmed=parent["confirmed"] or bool(pa[s]),source_pa=parent["pa"])
                    signals.append(test)
                    del retests[s]
            live = [q for q in levels[s] if i-q.index<=60]
            if live and s not in waiting:
                node = min(live,key=lambda q:s*q.value)
                if s*(x-node.value)<0 and s*(float(rows[i-1].close)-node.value)>0:
                    waiting[s] = node,i,x,prior
            levels[s] = [q for q in live if s*(x-q.value)>=0]
            if s in waiting:
                node,start,old,trend = waiting[s]
                low = x if s*(x-old)<0 else old
                if s*(close-node.value)>0:
                    entry = event("return",node,start,low,trend)
                    signals.append(entry)
                    retests[s] = entry,node,i
                    del waiting[s]
                elif i-start+1>=10:
                    del waiting[s]
                else:
                    waiting[s] = node,start,low,trend
        point = confirm(rows,i,nodes)
        trend,highs,lows = direction(nodes)
        if point:
            levels[-point.sign].append(point)
            if trend==-point.sign:
                s = trend
                signals.append(event("trend",point,point.index,point.value,trend))
        clean = [q for q in signals if not any(t["kind"]==q["kind"] and t["side"]!=q["side"]
                                             for t in signals)]
        yield dict(day=r.time,trend=trend,highs=highs,lows=lows,point=point,signals=clean,
                   pa=pa,ambiguous=len(signals)-len(clean))
