"""Сопоставление на историческом составе и подготовка закрытой колоды."""
from collections import defaultdict
from statistics import mean,median

from backtesting.horizon import LABELS
from market_data.snapshots import digest
from research.horizon_data import START,VERSION
from research.short_plan import NAMES
from trend_models.horizon import DETECTORS,signal

MODELS = tuple(k for k in LABELS if k.split("_")[0] in (*DETECTORS,"combined","rank","regime","ranked"))


def vote(item,k):
    if k in ("ranked","ranked_pa"):
        side=signal(item,"combined_pa" if k=="ranked_pa" else "combined")
        return side if side==item.get("regime") else 0
    return signal(item,k)


def outcome(data,s,i):
    days = data["dates"]
    if i+5>=len(days):
        return "pending",None
    d,first,last = days[i],days[i+1],days[i+5]
    seg = data["segments"][s]
    if seg.get(last)!=seg[d]:
        return "break",None
    prices=data["series"][s]
    return "done",round((prices[last][3]/prices[first][0]-1)*100,6)


def describe(values):
    observed = [v for v in values if v is not None]
    return dict(n=len(values),complete=len(observed),
                mean=round(mean(observed),4) if observed else None,
                median=round(median(observed),4) if observed else None,
                positives=sum(x>0 for x in observed))


def compare(data):
    events,ratings,missing,spread = [],[],[],[]
    groups=defaultdict(list)
    days=data["dates"]
    for i,d in enumerate(days):
        if d<START:
            continue
        cohort=data["months"][d[:7]]
        universe=data["panel"].get(d,{})
        group=defaultdict(list)
        for s,weight in cohort["weights"].items():
            row=universe.get(s)
            if not row:
                reason="missing" if d not in data["segments"][s] else (
                    "warmup" if data["segments"][s][d]>days[i-60] else "thin")
                missing.append(dict(day=d,symbol=s,as_of=cohort["date"],reason=reason))
                continue
            state,value=outcome(data,s,i)
            if row.get("place"):
                ratings.append(dict(day=d,symbol=s,as_of=cohort["date"],weight=weight,
                    **{k:row[k] for k in ("score","place","eligible","rank","regime","value20")},
                    close=data["series"][s][d][3]))
                if row["rank"]:
                    group[row["rank"]].append(value)
            for k in MODELS:
                side=vote(row,k)
                if side:
                    result=side*value if value is not None else None
                    for bucket in ("all","A" if d<"2022" else "B",d[:4]):
                        groups[bucket,k,side].append(result)
                    if k in (*DETECTORS,"rank","regime","combined"):
                        events.append(dict(day=d,symbol=s,as_of=cohort["date"],model=k,side=side,
                            pa=row["pa"],zone=row["zone"],regime=row.get("regime"),state=state,
                            entry=days[i+1] if i+1<len(days) else None,
                            until=days[i+5] if i+5<len(days) else None,change=result,
                            anchor=row["anchor"] if k=="avwap" else None,
                            pivot=row["pivot"] if k=="retest" else None))
        if group[1] and group[-1] and None not in group[1]+group[-1]:
            a,b=mean(group[1]),mean(group[-1])
            spread.append(dict(day=d,top=a,bottom=b,diff=a-b))
    stats=[dict(period=part,model=k,side=side,**describe(groups[part,k,side]))
           for part in ["all","A","B",*sorted({x[:4] for x in days if x>=START})]
           for k in MODELS for side in (1,-1)]
    return stats,events,ratings,missing,spread


def sample(data):
    """Выбор без использования знака и величины будущего движения."""
    dates=data["dates"]
    options=defaultdict(list)
    for i,d in enumerate(dates):
        if d<START or i+5>=len(dates):
            continue
        for s in NAMES:
            row=data["panel"].get(d,{}).get(s)
            if row and all(x in data["segments"][s] for x in dates[i-59:i+1]):
                quarter=(d[:4],(int(d[5:7])-1)//3)
                options[quarter,bool(row["combined"])].append((digest([VERSION,d,s]),s,i))
    chosen=[]
    for (_,active),items in sorted(options.items()):
        chosen.extend(sorted(items)[:2 if active else 1])
    return sorted(chosen)


def deck(data):
    dates=data["dates"]
    cards=[]
    for token,s,i in sample(data):
        d=dates[i]
        state,move=outcome(data,s,i)
        # Не отбрасываем задним числом неудобное наблюдение.
        series=data["series"][s]
        last=series[d][3]
        volume=median(series[x][4] for x in dates[i-59:i+1])
        def scale(day):
            row=series.get(day)
            return [*[round(100*v/last,4) for v in row[:4]],round(row[4]/volume,3)] if row else None
        row=data["panel"][d][s]
        cards.append(dict(id=token,history=[scale(day) for day in dates[i-59:i+1]],
            answer=dict(symbol=s,date=d,until=dates[i+5],state=state,move=move,
                algorithm=row["combined"],signals={k:row[k] for k in DETECTORS},
                future=[scale(day) for day in dates[i+1:i+6]] if state=="done" else [])))
    return cards
