"""H13. Воспроизводимая серия исполнения, выходов, пробоев и переворотов."""
import json
import sys
import zlib

from backtesting.replay_minutes import Tape
from market_data.snapshots import digest,encode
from research.pulse_config import read as h12
from research.pulse_release import STUDY,VOLUME
from research.replay_check import compare_exit,compare_order,grouped,summary,validate_dense
from research.replay_plans import alerts,inside,setup
from research.replay_recent import recent
from research.replay_config import HOME,PROTOCOL,check
from research.replay_sources import Minutes
from research.rotation_mix import FEES,inputs
from research.rotation_study import PIVOTS,read as h10
from research.rotation_tape import tapes
from research.transition_config import read as h11
from research.transition_study import DIRECTIONS,SIGNALS

LABELS = {
    "base":"H9 · полный состав", "noPL":"H9 без покупок PA", "local":"H9 · местные коды",
    "fixed":"Только первоначальный SL","cost":"После 1 R к цене входа","half":"После 1 R защита половины хода",
    "level":"Возврат за уровень", "pa":"Возврат с PA", "volume":"Возврат и 15М",
    "together":"Возврат, 15М и PA", "clean":"15М и PA без спорных баров",
    "add15":"H9 и резерв 15М", "addPA":"H9 и резерв 15М с PA",
    "now":"Возврат · выход", "nowFlip":"Возврат · переворот",
    "wait":"Удержание · выход", "waitFlip":"Удержание · переворот",
    "strong":"От 4 баллов · выход", "strongFlip":"От 4 баллов · переворот",
}
EXITS = ("fixed","cost","half")
CORE = ("base","noPL")
DETAIL = ("C","all","2022")
BARS = {"hh":"1Ч → 1Ч","hm":"1Ч → 1М","mh":"1М → 1Ч","mm":"1М → 1М"}


def job_list(period):
    for name in LABELS:
        if period not in DETAIL and name not in CORE:
            continue
        for mode in BARS:
            if mode in ("mh","hm") and (name not in CORE or period not in DETAIL):
                continue
            for side in DIRECTIONS:
                if side!="both" and (name not in (*CORE,"volume","together") or mode in ("mh","hm")):
                    continue
                yield name,mode,side


def details(a,tape):
    fills = [dict(id=uid,stamp=stamp,qty=qty,price=price,reason=why)
             for uid,(_,out) in tape.filled.items() for stamp,qty,price,why in out["fills"]]
    return dict(trades=a["trades"],orders=a["decisions"],moves=a["changes"],fills=fills)


def compare(metrics):
    for p in ("C","all"):
        for fee in FEES:
            for mode in ("hh","mm"):
                a,b = [metrics["/".join((p,fee,"both",mode,k))] for k in CORE]
                yield dict(period=p,fee=fee,mode=mode,base=a["pct"],noPL=b["pct"],
                           base_dd=a["dd"],noPL_dd=b["dd"],gain=round(b["pct"]-a["pct"],5),
                           passed=b["nav"]>a["nav"] and b["dd"]<=a["dd"])


def run(verify=False,fetch=False):
    check()
    if verify and fetch:
        raise ValueError("Проверка без сети")
    b,m,items = inputs()
    previous = h12("study",STUDY)
    x,y = h10("pivots",PIVOTS),h11("signals",SIGNALS)
    if tapes(m)[1]!=x["links"] or previous["dates"]!=b["dates"] or y["source"]!=PIVOTS:
        raise ValueError("Нельзя смешивать срезы")
    strategies,patterns = setup(items,x,y,h12("intraday",VOLUME))
    signals,warnings = alerts(x,y)
    minutes = Minutes(m,fetch)
    fresh = recent(minutes)
    windows = {p:b["dates"][p] for p in DETAIL}
    for year in range(2017,2027):
        if year!=2022:
            windows[str(year)] = [d for d in b["dates"]["all"] if d.startswith(str(year))]
    cache,scores,curves,books = {},{},{},{}
    orders,matched,totals,rotations,controls,dense = [],[],[],[],[],[]
    for p,days in windows.items():
        for fee in FEES:
            for name,mode,side in job_list(p):
                key = "/".join((p,fee,side,mode,name))
                direction = DIRECTIONS[side]
                choices = strategies.get(name,strategies["base"])
                pool = [c for c in choices if (not direction or c["side"]==direction) and inside(c,days)]
                turns = [c for c in signals.get(name.removesuffix("Flip"),[]) if inside(c,days)]
                plan = Tape(m,minutes,turns,name.endswith("Flip"),name if name in EXITS else "base",mode,cache)
                a = plan.run(pool,days,fee,name in ("add15","addPA"))
                v = scores[key] = summary(plan,a)
                if direction and any(q["side"]!=direction for q in a["trades"]):
                    raise ValueError("Встречная заявка "+key)
                if mode=="hh" and name in CORE and p in DETAIL:
                    old = previous["scores"]["/".join((p,fee,side,name))]
                    if any(v[k]!=value for k,value in old.items()):
                        raise ValueError("Расхождение H12 "+key)
                    controls.append(key)
                if side!="both" or p not in DETAIL:
                    continue
                if name=="local" and p=="C" and mode=="mm":
                    ref = Tape(m,minutes,full=True)
                    other = ref.run(pool,days,fee)
                    validate_dense(a,other)
                    dense.append(dict(account=key,n=v["n"],full=sum(t["expanded"] for t in other["trades"]),
                                      short=sum(t["expanded"] for t in a["trades"])))
                if name in CORE and mode=="hh":
                    checks = [compare_order(c,budget,minutes,fee) for c,budget in plan.sent]
                    if sum(bool(q["hour_qty"]) for q in checks)!=v["n"]:
                        raise ValueError("Расхождение входов")
                    orders.extend(dict(account=key,**q) for q in checks)
                if name in CORE and mode=="mm":
                    pairs = list(compare_exit(plan,a,fee))
                    if len(pairs)!=4*v["n"]:
                        raise ValueError("Потеря пар")
                    matched.extend(dict(account=key,**r) for r in pairs)
                    totals.extend(dict(account=key,**r) for r in grouped(pairs))
                if turns:
                    for r in plan.log:
                        rotations.append(dict(account=key,warning=plan.filled[r["id"]][1]["turn_day"],**r))
                if name in CORE or mode=="mm" and p=="C":
                    books[key] = details(a,plan)
                    curves[key] = a["curve"]
            print(p,fee,len(scores),len(minutes.log),len(minutes.remote.requests),flush=True)
    result = dict(protocol=PROTOCOL,previous=STUDY,volume=VOLUME,scores=scores,books=books,curves=curves,
        dates=windows,orders=orders,pairs=matched,paired=totals,turns=rotations,warnings=warnings,
        patterns=patterns,fresh=fresh,controls=controls,dense=dense,decision=list(compare(scores)),
        sessions=[minutes.log[q] for q in sorted(minutes.log)],requests=minutes.remote.requests,
        omitted=x["missing"],labels=LABELS,modes=BARS)
    target = HOME/"study.z"
    raw = encode(result)
    if not verify:
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(zlib.compress(raw,4))
        tmp.replace(target)
    if zlib.decompress(target.read_bytes())!=raw:
        raise ValueError("Изменение результата")
    print(digest(result),len(raw),flush=True)


if __name__=="__main__":
    run("--verify" in sys.argv,"--fetch" in sys.argv)
