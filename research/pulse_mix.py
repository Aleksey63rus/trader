"""H12. Компоненты до постановки заявки и честный ежегодный выбор."""
from itertools import combinations
from math import comb, fsum
import sys

from research.pulse_config import check, store
from research.rotation_mix import FEES, inputs
from research.rotation_tape import tapes
from research.transition_check import STUDY
from research.transition_config import read
from research.transition_study import Scenario, simulate

PARTS = {"M":"Средние · Long","K":"Канал · Long","P":"Price Action · Long",
         "Q":"Price Action · Short","S":"Отбой · Short"}
FULL = "".join(PARTS)
SETS = tuple("".join(c) for i in range(1,len(FULL)+1) for c in combinations(FULL,i))


def component(c):
    return {("average",1):"M",("channel",1):"K",("pa_turn",1):"P",
            ("pa_turn",-1):"Q",("pullback",-1):"S"}[c["owner"],c["side"]]


def marginal(values, part):
    """Средний вклад по всем перестановкам. Пустой счёт хранит деньги без процентов."""
    def value(key):
        return values[key] if key else 0
    terms = []
    for key in SETS:
        if part in key:
            k = len(key)-1
            terms.append((value(key)-value(key.replace(part,"")))/(len(FULL)*comb(len(FULL)-1,k)))
    return fsum(terms)


def choose(scores):
    eligible = []
    for code in SETS:
        records = [scores[t,code] for t in FEES]
        if min(r["n"] for r in records)>=40:
            eligible.append((min(r["pct"]-r["dd"] for r in records),code))
    if not eligible:
        return FULL,None
    merit,code = min(eligible,key=lambda r:(-r[0],len(r[1]),r[1]))
    return code,merit


def run(verify=False):
    check()
    old = read("study",STUDY)
    b,m,items = inputs()
    tapes(m)
    core = [(c,component(c)) for c in items if c["owner"]!="sweep"]
    if {part for _,part in core}!=set(PARTS):
        raise ValueError("Изменился состав")
    cases = {key:Scenario(key,[c for c,part in core if part in key]) for key in SETS}
    days = b["dates"]["all"]
    windows = {"to"+str(year):[d for d in days if d[:4]<str(year)] for year in range(2018,2027)}
    outcomes, roll, effects = [],[],[]
    for p,dates in {**windows,"C":b["dates"]["C"],"all":days}.items():
        scores = {}
        for f in FEES:
            for code,scenario in cases.items():
                v = simulate(m,scenario,f,dates,"both")[0]
                scores[f,code] = v
                outcomes.append(dict(period=p,tariff=f,code=code,**v))
            if p in windows:
                continue
            if scores[f,FULL]!=old["scores"][f"{p}/{f}/both/base"]:
                raise ValueError("Другая база H9")
            for code in PARTS:
                row = dict(period=p,fee=f,code=code,title=PARTS[code])
                for k in ("pct","dd"):
                    values = {a:scores[f,a][k] for a in SETS}
                    row["mean_"+k] = marginal(values,code)
                    row["remove_"+k] = values[FULL]-values[FULL.replace(code,"")]
                effects.append(row)
            for k in ("pct","dd"):
                if abs(sum(q["mean_"+k] for q in effects if q["period"]==p and q["fee"]==f)
                       -scores[f,FULL][k])>1e-7:
                    raise ValueError("Распределение вклада")
        if p in windows:
            code,merit = choose(scores)
            roll.append(dict(year=p[2:],cutoff=dates[-1],code=code,merit=merit,
                investor=scores["investor",code]["n"],trader=scores["trader",code]["n"]))
        print(p,len(outcomes),flush=True)
    store("mix",dict(parts=PARTS,accounts=outcomes,roll=roll,effects=effects,reference=STUDY),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
