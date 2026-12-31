"""H10. Сопоставимые счета с удержанием, выходом и переворотом."""
from functools import partial
import json
import sys
import zlib

from backtesting.adapt import MAIN,queue
from backtesting.structure import account
from backtesting.rotation import Rotation,unique
from market_data.snapshots import digest
from research.adapt_study import audit,extended
from research.rotation_mix import HOME,PROTOCOL,FEES,inputs,store,prior
from research.rotation_tape import tapes

PIVOTS = "6626636d0386f7a4876526108c9ed82cbf707aa847c099c926930507363e44fc"
MIX = "cddce14b39710a0bb1ad6d269068f71c88f59fbbf704ce79aa6061f66e30aafd"
LABELS = {
    "base":"H9", "trend":"ZigZag по тренду", "trim":"Тренд и выход при возврате",
    "flip":"Тренд и переворот", "trimPA":"Тренд и выход по PA",
    "flipPA":"Тренд и переворот по PA","recover":"Возврат за опору",
    "recoverPA":"Возврат с PA","test":"Повторный тест","testPA":"Тест с PA",
    "counter":"Возврат против тренда","counterPA":"Против тренда с PA",
    "local":"Локальный пробой H9","localPA":"Локальный с PA",
    "avoid":"H9 без PA против ZigZag","aligned":"H9 только с PA по тренду",
    "close":"H9 и выход по возврату с PA","reverse":"H9 и переворот с PA",
    "add":"H9 и новые возвраты с PA","addLocal":"H9 и локальные с PA",
    "both":"Тренд и переворот с PA ±1%","wideTest":"Повторный тест с PA ±1%",
    "wideReturn":"Возврат с PA ±1%","wideAdd":"H9 и новые возвраты с PA ±1%",
    "localWide":"Локальный с PA ±1%","trendWide":"ZigZag по тренду ±1%",
    "exitWide":"Тренд и выход по PA ±1%",
}
FOCUS = ("trend","trim","flip","trimPA","flipPA","recover","recoverPA","test","testPA","close",
         "reverse","base","add","wideAdd","both","wideTest","wideReturn","trendWide","exitWide")


def read(name,version):
    raw = json.loads(zlib.decompress((HOME/(name+".z")).read_bytes()))
    if digest(raw)!=version or raw["protocol"]!=PROTOCOL:
        raise ValueError("Неверный срез "+name)
    return raw


def variants(pool,new,tags):
    base = [c for c in pool if c["owner"]!="sweep"]
    local = [c for c in pool if c["owner"]=="sweep"]
    local_pa = [c for c in local if tags[c["id"]]["pa"]]
    trend = [c for c in new if c["kind"]=="trend"]
    recover = [c for c in new if c["kind"]=="return"]
    test = [c for c in new if c["kind"]=="test"]
    counter = [c for c in recover if c["against"]]
    def pa(items):
        return [c for c in items if c["confirmation"]]
    def wide(items):
        return [dict(c,both_prices=True) for c in items]
    turns = recover+test
    valid = pa(turns)
    for name,items in (("base",base),("trend",trend),("recover",recover),("recoverPA",pa(recover)),
        ("test",test),("testPA",pa(test)),("counter",counter),("counterPA",pa(counter)),
        ("local",local),("localPA",local_pa),("wideTest",wide(pa(test))),("wideReturn",wide(pa(recover))),
        ("localWide",wide(local_pa)),("trendWide",wide(trend))):
        yield name,items,[],False,False
    for name,limit in (("avoid",0),("aligned",1)):
        yield name,[c for c in base if c["owner"]!="pa_turn" or
                    tags[c["id"]]["trend"]*c["side"]>=limit],[],False,False
    for name,extra in (("add",unique(valid)),("addLocal",local_pa),("wideAdd",wide(unique(valid)))):
        yield name,base+extra,[],False,True
    for name,items,events,flip in (("trim",trend,turns,False),("flip",trend,turns,True),
            ("trimPA",trend,valid,False),("flipPA",trend,valid,True),
            ("close",base,valid,False),("reverse",base,valid,True),
            ("exitWide",wide(trend),wide(valid),False),("both",wide(trend),wide(valid),True)):
        yield name,items,events,flip,False


def simulate(m,days,t,name,items,events,flip,residual):
    tape = Rotation(m,events,flip)
    planner = partial(queue,residual=residual)
    a = account(tape,items,days,MAIN,t,True,planner=planner,after_close=tape.after_close)
    audit(name,a)
    tape.reconcile(a)
    result = extended(a)
    flips = [q for q in tape.log if "reverse_net" in q]
    summary = dict(result,turned=len(tape.log),requested=sum(bool(q["reverse"]) for q in tape.log),
                   flipped=len(flips),flip_net=round(sum(q["reverse_net"] for q in flips),2),
                   flip_wins=sum(q["reverse_net"]>0 for q in flips),
                   largest=max((q["reverse_net"] for q in flips),default=None))
    return summary,a,tape.log


def run(verify=False):
    ref = prior()
    x = read("pivots",PIVOTS)
    b,m,original = inputs()
    if tapes(m)[1]!=x["links"]:
        raise ValueError("Разные источники")
    for c,r in zip(x["items"],x["records"],strict=True):
        if c["id"]!=r["id"]:
            raise ValueError("Порядок")
        c["against"] = c["side"]*r["trend"]<0
    scores,rotations,curves,details,sensitivity = {},[],{},{},{}
    missing = {r["symbol"] for r in x["missing"]}
    for p,days in b["dates"].items():
        def window(items):
            return [c for c in items if days[0]<=c["day"] and c.get("through",c["end"])<=days[-1]]
        pool,new = window(original),window(x["items"])
        for fee in FEES:
            for name,items,events,flip,residual in variants(pool,new,x["tags"]):
                key = "/".join((p,fee,name))
                q,a,log = simulate(m,days,fee,name,items,events,flip,residual)
                if name in ("base","local"):
                    old = ref["/".join((p,fee,"both","main" if name=="base" else "sweep"))]
                    if old!={k:q[k] for k in old}:
                        raise ValueError("Расхождение с H9 "+key)
                scores[key] = q
                rotations.extend(dict(account=key,**r) for r in log)
                if p in ("C","all"):
                    curves[key] = a["curve"]
                    if fee=="investor":
                        details[key] = {k:a[k] for k in ("trades","decisions","changes")}
                    if name in FOCUS:
                        kept = [c for c in items if c["symbol"] not in missing]
                        turns = [c for c in events if c["symbol"] not in missing]
                        sensitivity[key] = simulate(m,days,fee,name,kept,turns,flip,residual)[0]
        print(p,len(scores),len(rotations),flush=True)
    if set(k.split("/")[-1] for k in scores)!=set(LABELS):
        raise ValueError("Названия вариантов")
    store("study",dict(scores=scores,rotations=rotations,curves=curves,details=details,
          sensitivity=sensitivity,dates=b["dates"],pivots=PIVOTS,labels=LABELS),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
