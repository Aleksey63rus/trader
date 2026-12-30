"""H5. Исторические составы и промежуточная проверка семи бумаг на часах H3."""
from collections import defaultdict
from decimal import Decimal as D
from itertools import groupby
import json
import sys
from types import SimpleNamespace
import zlib

from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from backtesting.protect import Protection, RULES
from market_data.m5_terms import conditions
from market_data.snapshots import digest, encode
from research import fractal_study, fractal_publish, pa_hours, pa_intraday_check, shorts
from research.exit_scale import factor
from research.exit_wide import ISSUER
from research.fractal_hours import prepare, times
from research.fractal_wide import Hourly, market
from research.m1 import save
from research.pa_moex_publish import trades, sensitivity
from research.protect_study import HOME, NAMES, FEES, config
from trend_models.fractal_stop import organize
from trend_models.price_action import candles
from trend_models.protect import snapshots


class Panel(Protection,Hourly):
    panel = True


def grid(bridge):
    for f in FEES:
        for name in RULES:
            for period in ("all","A","B","2022"):
                for side in (("both","long","short") if not bridge and period=="all" else ("both",)):
                    yield Test(period,f,version=name,side=side)
            if not bridge:
                for case in ("double","block22","matched","no_rights"):
                    yield Test("all",f,version=name,case=case)


def setup(data,tape):
    v = market(data,tape)
    v.issuer = ISSUER
    v.blocked = {(r.symbol,d) for d,rights in v.rights.items() for r in rights.values()}
    v.context = {}
    for s,values in data["series"].items():
        parts = defaultdict(list)
        for d in data["dates"]:
            if d in values and d in v.segments[s]:
                parts[v.segments[s][d],factor(s,d)].append(d)
        blocked = {d for q,d in v.blocked if s==q}
        for group in parts.values():
            rows = candles((d,*values[d][:4]) for d in group)
            v.context.update({(s,x.day):x for x in snapshots(rows,blocked)})
    return v


def normalize_m5(v):
    # В H3 у источника латинская M, у фильтра кириллическая М.
    # Исправляем только представление для H5. Архив H3 остаётся воспроизводимым.
    for rights in v.rights.values():
        for payment in rights.values():
            if payment.level=="M5":
                payment.level="М5"


def seven(data):
    # MGNT не входил в топ-30 в конце опыта. Берём весь ряд семёрки из H3.
    source = fractal_study.source()
    h = pa_hours.prepare(source)
    if h["key"]!=fractal_study.HOURS:
        raise ValueError("Неверные часы семи бумаг")
    pa_intraday_check.repair(h,source)
    days = data["dates"]
    calendar = set(days)
    tape = SimpleNamespace(terms={},volumes={},levels={},bars={})
    tape.rows = lambda s,d:tape.bars.get((s,d),())
    for s in NAMES:
        bars = h["data"]["symbols"][s]["rows"]
        last = 0
        for d,group in groupby(bars,key=lambda row:row[0][:10]):
            if d not in calendar:
                continue
            lo,hi = times(d)
            rows = [(r[0][11:16],r[1],r[2],r[3],int(r[5])) for r in group if lo<=r[0][11:16]<hi]
            tape.bars[s,d] = rows
            tape.terms[s,d] = conditions(s,d)
            tape.volumes[s,d] = last
            last = next((r[4] for r in rows if r[0]=="11:00"),0)
        for n,points,*_ in fractal_study.frames(bars,(8,)):
            tape.levels[s,n] = organize(points,days,lambda d:times(d)[1])
    missing = [(s,d) for s in NAMES for d in days if d>="2017-02-01" and (s,d) not in tape.bars]
    if missing:
        raise ValueError("Нет полных данных H3 "+str(missing[:5]))
    subset = {**data,"series":{s:data["series"][s] for s in NAMES},
              "panel":{d:{s:{"member":True} for s in NAMES if d in data["series"][s]} for d in days},
              "months":{m:{"weights":dict.fromkeys(NAMES,1)} for m in data["months"]}}
    return subset,tape


def evaluate(v,tape,t,prev):
    account = Panel(v,tape,t)
    days = account.simulate()
    counts,deals = shorts.verify(v,account,t,days,entry_check=lambda d,o,tag:tag=="11:00",
                                 terms_at=lambda s,d:account.params[s,d])
    score = shorts.score(t,days,counts,deals)
    if t.key in prev and score["daily_proof"]!=prev[t.key]["daily_proof"]:
        raise ValueError("Изменился контроль H3 "+t.key)
    marks = {}
    for _,prices,_ in v.history:
        marks.update(prices)
    book = trades(t.key,days,marks)
    if sum((D(str(x["pnl"])) for x in book),D(0))-days[-1]["monthly"]!=days[-1]["equity"]-100000:
        raise ValueError("Баланс "+t.key)
    score.update(sensitivity(book,score))
    score.update(model=t.version,key=t.key,control=t.key in prev,moves=sum(x["kind"]=="move" for x in account.log),
                 notices=len(account.notices),split_days=len(account.ratios))
    raw=plain(dict(days=days,log=account.log,notices=account.notices,book=book,
                   splits=[(s,d,str(k)) for (s,d),k in account.ratios.items()]))
    return score,raw


def run(bridge=False,verify=False):
    mode = "bridge" if bridge else "wide"
    cfg = dict(primary=config(),previous=fractal_publish.WIDE,mode=mode,tests=[t.key for t in grid(bridge)])
    root = HOME/digest(cfg)
    root.mkdir(parents=True,exist_ok=True)
    save(root/"registration.json",encode(cfg))
    previous = fractal_publish.load("wide.z",fractal_publish.WIDE)
    data,tape,issues = prepare()
    if tape.proof!=previous["proof"] or digest(issues)!=digest(previous["scale"]):
        raise ValueError("Изменились часы Топ-30")
    print(root.name,len(cfg["tests"]),tape.pages,flush=True)
    if bridge:
        data,tape = seven(data)
    v = setup(data,tape)
    orders = digest(plain(v.orders))
    if not bridge and (orders!=previous["orders"] or len(data["months"])!=119 or
                       any(len(x["weights"])!=30 for x in data["months"].values())):
        raise ValueError("Изменение состава или входов")
    prior = {} if bridge else previous["results"]
    revised = {}
    for t in grid(bridge):
        if t.case=="matched" and t.key in prior:
            legacy,_ = evaluate(v,tape,t,prior)
            revised[t.key] = legacy["net_pct"]
    normalize_m5(v)
    stats = {}
    for i,t in enumerate(grid(bridge)):
        score,raw = evaluate(v,tape,t,{} if t.key in revised else prior)
        path = root/(digest(t.key)+".z")
        body = encode(raw)
        if not verify:
            save(path,zlib.compress(body,level=2))
        if zlib.decompress(path.read_bytes())!=body:
            raise ValueError("Расхождение "+t.key)
        stats[t.key] = dict(score,proof=digest(raw))
        if i%10==0:
            print(i,t.key,flush=True)
    result = plain(dict(root=root.name,results=stats,orders=orders,months=data["months"],revised=revised,
                    hours=fractal_study.HOURS if bridge else previous["proof"]))
    path = HOME/(mode+".json")
    if not verify:
        save(path,encode(result))
    if json.loads(path.read_bytes())!=result:
        raise ValueError("Расхождение повторного прогона")
    print("OK",len(stats),sum(x["control"] for x in stats.values()),digest(result))


if __name__=="__main__":
    run("--bridge" in sys.argv,"--verify" in sys.argv)
