"""H7. Восстановление очереди ДО проверки цены и объёма следующего часа."""
from collections import Counter, defaultdict
from datetime import date
from math import log
from statistics import fmean
import zlib

from backtesting.pilot_metrics import plain
from market_data.snapshots import ROOT, digest, encode
from research import fractal_publish
from research.adaptive_data import context, label, HORIZON
from research.exit_scale import factor
from research.exit_wide import ISSUER, SECTOR
from research.fractal_hours import prepare, times
from research.m1 import save
from research.management_data import inputs, panel
from research.protect_wide import setup
from risk.shorts import allowed, fraction

HOME = ROOT/"data/research/selection_20261230"
DOC = ROOT/"docs/SELECTION_PROTOCOL.md"


def build():
    data,tape,_=prepare()
    old=fractal_publish.load("wide.z",fractal_publish.WIDE)
    v=setup(data,tape)
    if digest(plain(v.orders))!=old["orders"] or tape.proof!=old["proof"]:
        raise ValueError("Не совпали сигналы H3")
    days=data["dates"]
    cfg=inputs()
    index=cfg["index"]
    rights=defaultdict(float)
    for d,r in v.rights.items():
        for pay in r.values():
            rights[pay.symbol,d]+=float(pay.per_share)
    cases,skipped=[],Counter()
    channels=defaultdict(dict)
    for i,d in enumerate(days):
        if d<"2017-02-01" or d>"2026-12-26":
            continue
        for s,orders in sorted(v.orders.get(d,{}).items()):
            candidate=label(orders)
            if not candidate or not v.eligible(s,d):
                continue
            side,owner=candidate
            def skip(why):
                skipped[why]+=1
            if i+HORIZON+1>=len(days) or days[i+HORIZON+1]>"2026-12-26":
                skip("Неполный календарный горизонт");continue
            nextday=days[i+1]
            if (date.fromisoformat(nextday)-date.fromisoformat(d)).days>1:
                skip("Срок заявки");continue
            if not v.member(s,nextday) or not tape.terms.get((s,nextday)) or factor(s,d)!=factor(s,nextday):
                skip("Выбытие или условия");continue
            if side<0 and not allowed(nextday,"11:00"):
                skip("Запрет шорта");continue
            hist=days[i-60:i+1]
            if (any(not index.get(q) or q not in data["series"][s] or
                    v.segments[s].get(q)!=v.segments[s].get(d) or factor(s,q)!=factor(s,d) for q in hist)
                    or (s,d) not in v.context):
                skip("Нет 61 непрерывного наблюдения");continue
            lot,tick=tape.terms[s,nextday]
            x,levels=context(data["series"][s],hist,index,side,owner,v.context[s,d],s)
            known=v.context[s,d]
            snap=dict(atr=float(known.atr),trend=known.trend,floors=list(map(float,known.floors)),
                      ceilings=list(map(float,known.ceilings)))
            item=dict(id=s+"/"+d,symbol=s,issuer=ISSUER.get(s,s),sector=SECTOR.get(s,"other"),snapshot=snap,
                      day=d,start=nextday,end=days[i+HORIZON+1],side=side,owner=owner,
                      previous=int(tape.volumes.get((s,nextday),0)),tick=float(tick),lot=int(lot),
                      x=x,levels=levels,short=orders.get("short"))
            cases.append(item)
            channels[s][i+1]=True
    print("Сигналы",len(cases),skipped,flush=True)
    # Отдельная таблица исполнения. Её будущие строки не передаются модели выбора.
    streams={}
    for s,ids in channels.items():
        rows={}
        required={j for i in ids for j in range(i,i+HORIZON+1)}
        for j in sorted(required):
            d,prev=days[j],days[j-1]
            a=data["series"][s].get(d)
            snap=v.context.get((s,d))
            if not a or not snap:
                continue
            last=data["series"][s].get(prev)
            rate=float(fraction(prev,d))*0.14
            pivots=[]
            for side in (-1,1):
                for tag,event in v.levels[s,8].get((d,side),()):
                    if event.previous and event.prior_time[:10]>=v.segments[s].get(d,d):
                        pivots.append([side,tag,event.known,float(event.level),float(event.previous)])
            near=days[max(0,j-19):j+1]
            valid=[q for q in near if q in data["series"][s] and factor(s,q)==factor(s,d)]
            prices=[data["series"][s][q] for q in valid]
            close=[q[3] for q in prices]
            market=log(index[d]/index[near[0]]) if index.get(d) and index.get(near[0]) else 0
            rows[d]=dict(bars=tape.rows(s,d),high=a[1],low=a[2],close=a[3],
                prior=last[3] if last else None,ma=fmean(close[-10:]),
                floor=min(q[2] for q in prices[-3:]),ceiling=max(q[1] for q in prices[-3:]),
                trend=snap.trend,atr=float(snap.atr or 0),floors=list(map(float,snap.floors)),
                ceilings=list(map(float,snap.ceilings)),pivots=pivots,market=market,
                exits=v.orders.get(d,{}).get(s,{}).get("exits",[]),member=v.member(s,d),
                factor=float(factor(s,d)),borrow=rate,rights=rights[s,d],cover=int(times(d)[1][:2])-1)
        streams[s]=rows

    out=plain(dict(cases=cases,excluded=dict(skipped),streams=streams,days=days))
    base = panel()
    lookup = {c["id"]:c for c in out["cases"]}
    if len(lookup)!=len(cases) or days!=base["days"]:
        raise ValueError("Различия в календаре или повтор")
    for c in base["cases"]:
        k=c["id"]
        if (any(c[f]!=v for f,v in lookup[k].items() if f!="previous")
                or cfg["volumes"][k]!=lookup[k]["previous"]):
            raise ValueError("Расхождение H6 "+k)
    for s,days in base["streams"].items():
        if any(out["streams"][s][d]!=row for d,row in days.items()):
            raise ValueError("Расхождение ленты H6 "+s)
    HOME.mkdir(parents=True,exist_ok=True)
    save(HOME/"queue.z",zlib.compress(encode(out),2))
    print("Сверено",len(base["cases"]),len(lookup),len(channels),digest(out))


if __name__=="__main__":
    build()


PROTOCOL = "ae0e1ec8925f4237961e78f0f3414032b2e1cc205acce493b8793244bf134969"
QUEUE = "bd3b6d370360e496f60b4afc063ab6a3088848a7f68e12360d0de1035040d448"


def check():
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Менялся протокол H7")


def candidates():
    import json
    check()
    data = json.loads(zlib.decompress((HOME/"queue.z").read_bytes()))
    if digest(data)!=QUEUE:
        raise ValueError("Изменилась очередь H7")
    return data
