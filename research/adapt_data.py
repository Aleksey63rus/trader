"""H9. Подготовка пар, независимое обучение по датам и выпуск правил до исполнения."""
from bisect import bisect_left
from collections import Counter
import json
import sys
import zlib

from backtesting.structure import Market,execute
from market_data.snapshots import digest,encode
from research.adapt_sweep import HOME,PROTOCOL,check
from research.exit_rights import events
from research.fractal_hours import inputs
from research.m1 import save
from research.short_plan import source
from research.structure_data import dataset,FEATURES
from research.structure_study import benchmark,redistribute
from trend_models.adapt import describe,protect,predict,STOPS,GRID,LABELS,FEATURES as VARIABLES
from trend_models.false_breakout import bars,pivots
from trend_models.structure import budget,Config


def weekly_events(stream,series,days,segments):
    """Период закрывается в воскресенье. Использовать цены одного масштаба и сегмента."""
    for row in stream.values():
        row["events"]["168"] = []
    rows = [dict(date=d,high=q[1],low=q[2],close=q[3]) for d,q in sorted(series.items()) if d<=days[-1]]
    weeks = list(bars(rows,"W",days[-1]))
    number = {w.start:i for i,w in enumerate(weeks)}
    for p in pivots(weeks,"W"):
        i = bisect_left(days,p.known[:10])
        if i>=len(days):
            continue
        d = days[i]
        if d not in stream or not stream[d]["member"]:
            continue
        left = weeks[number[p.center[:10]]-2].start
        if left<segments.get(d,d) or any(
                not stream.get(t,{}).get("member") or stream[t]["factor"]!=stream[d]["factor"]
                for t in days[bisect_left(days,left):i]):
            continue
        stream[d]["events"]["168"].append([p.side,"00:00",p.known,float(p.level)*stream[d]["factor"],p.center])


def prepare():
    check()
    data = dataset()
    b = benchmark()
    m = Market(data,b["rates"])
    raw = inputs()
    rights = redistribute(data["days"],m.tape,events(raw,source()[2])[0])
    if len(rights)!=25:
        raise ValueError("Изменились выплаты H8")
    for symbol,tape in m.tape.items():
        weekly_events(tape,raw["series"][symbol],m.calendar,raw["segments"][symbol])
    items = m.signals(data["cases"]+data["extra"])
    if len({q["id"] for q in items})!=5858:
        raise ValueError("Неполный набор H8")
    for c in items:
        stream = m.tape[c["symbol"]]
        d = c["day"]
        c["features"] = describe(c,stream[d])
        if c["owner"]=="sweep":
            # Для всех SL сигнал до покупки отменяется при пересечении опоры H8.
            # Стоп 4% вычисляется только после получения цены исполнения.
            c["invalidation"] = protect(c,"own")[0]
            prior = stream.get(m.calendar[m.number[d]-1],{}).get("atr",0)
            c["prior_depth"] = c["side"]*(c["ref"]-c["levels"]["local"])/prior if prior else None
    return b,m,items


def paired(m,c):
    bars0 = m.tape[c["symbol"]][c["start"]]["bars"]
    opening = next((b[1] for b in bars0 if b[0]=="10:00"),None)
    limits = {s:budget(c,Config(),opening,100000,100000,0,protection=protect(c,s)) for s in STOPS}
    qty = min(b["n"] for b in limits.values())
    if not qty:
        return None,next(b["why"] for b in limits.values() if b["why"])
    orders = {}
    for s,b in limits.items():
        q,why,_ = execute(c,dict(b,n=qty),bars0,"investor")
        if not q:
            return None,why
        orders[s] = q
    if len({(q["tag"],q["px"],q["quantity"]) for q in orders.values()})!=1:
        return None,"Разный вход"
    starts,outcomes = {},[]
    for method,frame in GRID+[("pct",0)]:
        q = dict(orders[method],follow=frame)
        starts[method] = q["sl"]
        v = m.simulate(q,"investor",frame)
        outcomes.append(dict(net=v["net"],r=v["r"],pct=round(v["net"]*100/q["px"]/q["quantity"],7),
            exit=v["exit"],price=v["price"],last=v["last"],reason=v["reason"],
            moves=len(v["changes"])-1,mfe=v["mfe"],mae=v["mae"]))
    return dict(id=c["id"],owner=c["owner"],side=c["side"],symbol=c["symbol"],day=c["day"],
        entry=c["start"]+" "+q["tag"],end=c["end"],px=q["px"],qty=q["quantity"],levels=starts,
        x={k:c["features"][k] for k in VARIABLES},r=[q["r"] for q in outcomes[:-1]],outcomes=outcomes),""


def snapshot(c):
    return dict(id=c["id"],day=c["day"],start=c["start"],symbol=c["symbol"],owner=c["owner"],side=c["side"],
        sector=c["sector"],tick=c["tick"],lot=c["lot"],signal=c["levels"]["close"],base=c["base"],
        priority=c["priority"],atr=c["levels"]["atr"],ref=c.get("ref"),threshold=c.get("threshold"),
        depth_before=c.get("prior_depth"),levels={k:protect(c,k)[0] for k in STOPS if k!="pct"},
        x={k:c["features"][k] for k in (*VARIABLES,"crisis")})


def run(verify=False):
    _,m,items = prepare()
    print("H8",len(items),flush=True)
    examples,excluded = [],[]
    for i,c in enumerate(items):
        pair,why = paired(m,c)
        if pair:
            examples.append(pair)
        else:
            excluded.append(dict(id=c["id"],owner=c["owner"],reason=why))
        if i%250==0:
            m.memo.clear()
    decisions = predict(items,examples)
    cards = [dict(snapshot(c),**decisions[c["id"]]) for c in items]
    obj = dict(protocol=PROTOCOL,archive=FEATURES,labels=LABELS,cards=cards,
               examples=examples,excluded=excluded)
    raw = encode(obj)
    dest = HOME/"decisions.z"
    HOME.mkdir(parents=True,exist_ok=True)
    if not verify:
        save(dest,zlib.compress(raw,3))
    if zlib.decompress(dest.read_bytes())!=raw:
        raise ValueError("Изменились решения")
    print(digest(obj),Counter(r["owner"] for r in examples),len(excluded),flush=True)


if __name__=="__main__":
    run("--verify" in sys.argv)
