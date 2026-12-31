"""Дополнительная диагностика после основного сравнения H10. Выбор PA против прореживания."""
from collections import defaultdict
from random import Random
from statistics import fmean,median
import sys

from backtesting.adapt import MAIN,queue
from backtesting.structure import account
from research.adapt_study import extended
from research.rotation_mix import inputs,store
from research.rotation_config import STUDY
from research.rotation_study import read,PIVOTS


def sample(pool,tags,rand):
    groups = defaultdict(list)
    for c in pool:
        groups[c["day"][:4],c["side"]].append(c)
    return [c for g in groups.values() for c in rand.sample(g,sum(bool(tags[q["id"]]["pa"]) for q in g))]


def run(verify=False):
    tags = read("pivots",PIVOTS)["tags"]
    baseline = read("study",STUDY)["scores"]
    b,m,items = inputs()
    rng = Random(31122026)
    sims,drops,other = [],[],[]
    for p in ("C","all"):
        ds = b["dates"][p]
        pool = [c for c in items if c["owner"]=="sweep" and ds[0]<=c["day"] and c["end"]<=ds[-1]]
        def calc(cases,t="investor"):
            return extended(account(m,cases,ds,MAIN,t,planner=queue))
        yes = [c for c in pool if tags[c["id"]]["pa"]]
        no = [c for c in pool if not tags[c["id"]]["pa"]]
        if calc(yes)["nav"]!=baseline[p+"/investor/localPA"]["nav"]:
            raise ValueError("Состав")
        for t in ("investor","trader"):
            for label,group in (("pa",yes),("other",no)):
                for trend in (-1,0,1,None):
                    chosen = [c for c in group if trend is None or tags[c["id"]]["trend"]*c["side"]==trend]
                    other.append(dict(period=p,tariff=t,group=label,trend=trend,**calc(chosen,t)))
        for issuer in sorted({c["issuer"] for c in pool}):
            for label,group in (("local",pool),("localPA",yes)):
                drops.append(dict(period=p,issuer=issuer,model=label,
                                  **calc([c for c in group if c["issuer"]!=issuer])))
        for i in range(200):
            q = calc(sample(pool,tags,rng))
            sims.append(dict(period=p,trial=i,**q))
        m.memo.clear()
        vals = [s["pct"] for s in sims if s["period"]==p]
        print(p,len(pool),len(yes),len(drops),fmean(vals),median(vals),flush=True)
    store("diagnostic",dict(permutations=sims,drops=drops,strata=other,study=STUDY),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
