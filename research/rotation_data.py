"""H10. Дневные события и независимая проба исполнения на часовой ленте H9."""
from collections import Counter
from types import SimpleNamespace
import sys

from backtesting.adapt import MAIN,queue
from backtesting.structure import execute,path
from research.adaptive_data import context
from research.exit_rights import events
from research.exit_wide import ISSUER,SECTOR
from research.fractal_hours import inputs as panel
from research.management_data import inputs as indices
from research.rotation_mix import inputs,store
from research.short_plan import source
from research.rotation_tape import tapes,minute
from risk.shorts import allowed
from trend_models.adapt import protect
from trend_models.price_action import candles
from trend_models.rotation import scan


def segments(stream,days,keys):
    group,prev = [],None
    for day in days:
        r = stream.get(day)
        mark = (keys[day],r["factor"]) if r and day in keys else None
        if group and mark!=prev:
            yield group
            group = []
        if mark:
            group.append(day)
        prev = mark
    if group:
        yield group


def order(m,raw,index,s,history,signal,*,original_end=None):
    d = history[-1]
    row = m.tape[s][d]
    j = m.number[d]
    start,end = m.calendar[j+1],original_end or m.calendar[j+41]
    terms = m.tape[s][start]
    lot,tick = terms["terms"]
    side = signal["side"]
    # Признаки для очереди H9. Уровни опор берутся только из текущего события.
    snap = SimpleNamespace(trend=row["trend"],floors=(),ceilings=())
    x,l = context(raw["series"][s],history,index,side,"sweep",snap,s)
    l["local"] = signal["extreme"]
    ident = "/".join((s,d,signal["kind"]))
    c = dict(id=ident,day=d,symbol=s,start=start,end=end,side=side,owner="sweep",
        issuer=ISSUER.get(s,s),sector=SECTOR.get(s,"other"),levels=l,x=x,
        threshold=row["high" if side>0 else "low"],ref_day=signal["ref_day"],ref=signal["ref"],
        previous=terms["volume"],lot=int(lot),tick=float(tick),kind=signal["kind"],
        confirmation=signal["confirmed"],decision={"fixed":{"stop":"own","frame":24}})
    c["invalidation"] = protect(c,"own")[0]
    return m.signals([c])[0]


def single(m,c):
    """Один сигнал с пустым счётом. Результаты пересекающихся входов не суммируются."""
    item,b,_ = queue(m,[c],{},MAIN,100000,100000,0)[0]
    r = dict(sl=b["sl"],trigger=b["trigger"],status=b["why"],worst_pct=round(b["unit"]/b["trigger"]*100,4))
    if not b["n"]:
        return r
    o,r["status"],r["hour"] = execute(item,b,m.tape[c["symbol"]][c["start"]]["bars"],"investor")
    if o:
        dates = m.calendar[m.number[c["start"]]:m.number[c["through"]]+1]
        result = path(o,dates,m.tape[c["symbol"]],"investor",24)
        r.update(entry=c["start"]+" "+o["tag"],price=o["px"],qty=o["quantity"],
                 pct=round(100*result["net"]/o["px"]/o["quantity"],7),exit_price=result["price"],
                 moves=len(result["changes"])-1,**{k:result[k] for k in ("net","exit","reason","r","mfe","mae")})
    return r


def run(verify=False,fetch=False):
    _,m,original = inputs()
    tape,links = tapes(m,fetch)
    raw,index = panel(),indices()["index"]
    ex = events(raw,source()[2])[2]
    lookup = {(c["symbol"],c["day"]):{} for c in original}
    records,signals,ozon,drops,missing = [],[],[],Counter(),[]
    checked = 0
    for s,stream in sorted(m.tape.items()):
        for group in segments(stream,m.calendar,raw["segments"][s]):
            rows = candles((d,*(stream[d][k] for k in ("open","high","low","close"))) for d in group)
            points = list(scan(rows))
            for cut in sorted({len(rows)//2,len(rows)-9}):
                if cut>0:
                    if list(scan(rows[:cut]))!=points[:cut]:
                        raise ValueError("Будущее изменило узел "+s)
                    checked += cut
            for i,state in enumerate(points):
                d = state["day"]
                j = m.number[d]
                r = stream[d]
                drops["Две стороны"] += state["ambiguous"]
                if (s,d) in lookup:
                    lookup[s,d] = state
                if s=="OZON" and "2026-04-01"<=d<="2026-11-30":
                    p = state["point"]
                    ozon.append(dict(day=d,**{k:r[k] for k in ("open","high","low","close")},
                        **{k:state[k] for k in ("trend","highs","lows")},up=state["pa"][1],down=state["pa"][-1],
                        pivot=p.value if p else None,center=group[p.index] if p else None,
                        sign=p.sign if p else 0))
                for q in state["signals"]:
                    if i<60 or not raw["panel"].get(d,{}).get(s,{}).get("member"):
                        drops["Разогрев или состав"] += 1
                        continue
                    if j+41>=len(m.calendar) or m.calendar[j+41]>"2026-12-26":
                        drops["Край истории"] += 1
                        continue
                    start = m.calendar[j+1]
                    nxt = stream.get(start,{})
                    if (not nxt.get("member") or not nxt.get("terms") or nxt["factor"]!=r["factor"]
                            or d in ex[s] or any(not index.get(day) for day in group[i-60:i+1])):
                        drops["Условия или права"] += 1
                        continue
                    if q["side"]<0 and not allowed(start,"10:00"):
                        drops["Запрет шорта"] += 1
                        continue
                    c = order(m,raw,index,s,group[i-60:i+1],q)
                    if q["known"]>d or q["kind"]!="trend" and q["known"]>=q["breach"]:
                        raise ValueError("Неизвестная опора")
                    # Одинаковая граница выборки даже если SL мог сработать раньше.
                    c["through"] = c["end"]
                    if not stream.get(c["end"],{}).get("bars"):
                        outside = any(stream.get(day,{}).get("bars") and not stream[day]["member"]
                                      for day in m.calendar[j+1:j+42])
                        if not outside:
                            c["through"] = next((day for day in m.calendar[j+42:j+52]
                                                 if stream.get(day,{}).get("bars")),None)
                    if not c["through"]:
                        missing.append(dict(id=c["id"],symbol=s,day=d,end=c["end"],kind=q["kind"],
                                            side=q["side"],reason="Нет часовой ленты на горизонте"))
                        continue
                    signals.append(c)
                    records.append(dict(id=c["id"],symbol=s,day=d,end=c["end"],through=c["through"],trend=state["trend"],
                                        **q,**single(m,c)))
    if len(set(c["id"] for c in signals))!=len(signals):
        raise ValueError("Повтор дня")
    tags = {}
    for c in original:
        state = lookup[c["symbol"],c["day"]]
        tags[c["id"]] = dict(trend=state.get("trend",0),pa=state.get("pa",{}).get(c["side"],[]),
                              covered=bool(state))
    print("Без полного окна",Counter(r["symbol"] for r in missing))
    print(len(records),len(tags),sum(not t["covered"] for t in tags.values()),drops,checked)
    examples = [minute(m,c,tape[c["start"]]) for c in signals if c["symbol"]=="OZON" and c["start"] in tape]
    store("pivots",dict(items=signals,records=records,missing=missing,ozon=ozon,tags=tags,
                        drops=dict(drops),checked=checked,examples=examples,links=links),verify)


if __name__=="__main__":
    run("--verify" in sys.argv,"--fetch" in sys.argv)
