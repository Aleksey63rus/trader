"""Вклад семейств, доходности на общих датах и диагностика устойчивости."""
from datetime import date
from decimal import Decimal as D
from itertools import combinations, permutations
from math import prod
from statistics import fmean

import numpy as np

from backtesting.pilot_metrics import drawdown
from market_data.m5_terms import conditions
from research.blend_plan import BLOCK, CAPITAL, DRAWS, PERIODS, SEED, TESTS, STRESS, pairs
from research.m5_seven_protocol import POLICY
from risk.sizing import money, price_for, charge
from trend_models.alternatives import common, overlap


def bootstrap(curves,comparisons,*,draws=DRAWS,tests=TESTS):
    """Одинаковые выборки для всех пар, последний блок обрезан до длины участка."""
    names=sorted({n for ab in comparisons for n in ab})
    if not names or draws<20*tests or tests<1:
        raise ValueError("Недостаточное число выборок")
    days=[r["day"] for r in curves[names[0]]]
    if (len(days)<=2*BLOCK or days!=sorted(set(days)) or
        any([r["day"] for r in curves[k]]!=days for k in names)):
        raise ValueError("Нужны одинаковые неповторяющиеся даты")
    n=len(days)-1
    years=(date.fromisoformat(days[-1])-date.fromisoformat(days[0])).days/365.25
    eq=np.array([[float(r["equity"]) for r in curves[m]] for m in names],dtype=float).T
    if not np.isfinite(eq).all() or (eq<=0).any():
        raise ValueError("Некорректный капитал")
    logs=np.diff(np.log(eq),axis=0)
    sums=np.concatenate((np.zeros((1,len(names))),np.cumsum(np.tile(logs,(2,1)),axis=0)))
    def windows(width):
        return sums[width:width+n]-sums[:n]
    count,tail=divmod(n,BLOCK)
    blocks,part=windows(BLOCK),windows(tail)
    left,right=([names.index(x[j]) for x in comparisons] for j in (0,1))
    def diff(values):
        annual=np.exp(values/years)
        return 100*(annual[...,left]-annual[...,right])
    delta=diff(sums[n])
    rng=np.random.default_rng(SEED)
    values=np.empty((draws,len(comparisons)))
    for start in range(0,draws,1024):
        end=min(draws,start+1024)
        idx=rng.integers(0,n,size=(end-start,count+bool(tail)))
        sample=blocks[idx[:,:count]].sum(axis=1)
        if tail:
            sample+=part[idx[:,-1]]
        values[start:end]=diff(sample)
    k=int(draws*.05/tests)-1
    lower=np.partition(values,k,axis=0)[k]
    return [dict(annual=round(float(a),6),lower=round(float(b),6),observations=n,
                 blocks=count,tail=tail,draws=draws,tests=tests,order=k+1)
            for a,b in zip(delta,lower,strict=True)]


def contrasts(period,curves,results):
    names=[(f"{period}/{m}/{mode}",f"{period}/{ref}/base") for m,mode,ref in pairs()]
    summary=bootstrap(curves,names)
    for (a,b),row in zip(names,summary,strict=True):
        x,y=results[a],results[b]
        gap=round(x["drawdown_pct"]-y["drawdown_pct"],6)
        changes={}
        if a.endswith("/base"):
            for v in STRESS:
                aa,bb=a[:-4]+v,b[:-4]+v
                if aa in results and bb in results:
                    changes[v]=round(results[aa]["net_pct"]-results[bb]["net_pct"],6)
        robust=None
        if changes:
            robust=all(value>0 for mode,value in changes.items() if mode=="cost" or mode.startswith("no-"))
        yield dict(period=period,run=a,reference=b,**row,drawdown_delta=gap,
                   passed=row["lower"]>2 and gap<=0,robust=robust,sensitivity=changes)


def family_value(prefix,values):
    """Точное перечисление перестановок. Внутри трендового семейства доли не суммируются."""
    family=("trend","mean","strength")
    by_set={(): "cash", ("trend",):prefix, ("mean",):"mean", ("strength",):"strength",
            ("mean","strength"):"other",("trend","mean"):prefix+"_mean",
            ("trend","strength"):prefix+"_strength",family:prefix+"_both"}
    def value(subset):
        return D(str(values[by_set[tuple(k for k in family if k in subset)]]))
    changes={k:[] for k in family}
    for sequence in permutations(family):
        taken=[]
        for name in sequence:
            before=value(taken)
            taken.append(name)
            changes[name].append(value(taken)-before)
    if sum(map(sum,changes.values()))!=6*(value(family)-value([])):
        raise ArithmeticError("Сумма вкладов")
    # На копейках распределяем остаток по наибольшей дробной части.
    raw={k:sum(v)/6 for k,v in changes.items()}
    shares={k:money(v) for k,v in raw.items()}
    delta=value(family)-value([])-sum(shares.values())
    if delta:
        shares[max(family,key=lambda k:(raw[k]-shares[k])*delta)]+=delta
    return [dict(family=k,shapley=float(shares[k]),solo=float(value([k])-value([])),
                 last=float(value(family)-value(set(family)-{k})),
                 minimum=float(min(changes[k])),maximum=float(max(changes[k]))) for k in family]


def attribution(period,results):
    base={k.split("/")[1]:r["final"] for k,r in results.items()
          if k.startswith(period+"/") and k.endswith("/base")}
    for prefix in ("average","channel","pair","trend"):
        key=f"{period}/{prefix}_both/base"
        parts=results[key]["contribution"]
        actual=dict(mean=parts.get("mean",0),strength=parts.get("strength",0),
                    trend=round(sum(parts.get(m,0) for m in ("average","channel","momentum")),2))
        if round(sum(actual.values()),2)!=round(results[key]["final"]-CAPITAL,2):
            raise ArithmeticError("Вклады владельцев")
        for row in family_value(prefix,base):
            yield dict(run=key,actual=actual[row["family"]],**row)


def annual(key,curve):
    """Первый день года сравнивается с предыдущим закрытием, максимумы для таблицы локальные."""
    start=0
    for i,r in enumerate(curve[1:],1):
        if i+1<len(curve) and r["day"][:4]==curve[i+1]["day"][:4]:
            continue
        part=curve[start:i+1]
        a,b=part[0]["equity"],part[-1]["equity"]
        yield dict(run=key,year=r["day"][:4],initial=float(a),final=float(b),
                   net=round(float(100*(b/a-1)),5),dd=drawdown(part)["drawdown_pct"],
                   profit=round(float(b-a),2),days=i-start,
                   invested=sum(bool(x["shares"]) for x in part[1:]))
        start=i


def co_losses(period,curves,market):
    names=("average","channel","momentum","mean","strength","pair")
    for a,b in combinations(names,2):
        yield dict(period=period,left=a,right=b,**overlap(
            curves[f"{period}/{a}/base"],curves[f"{period}/{b}/base"],market.f.stress))


def fee_factor(market,s,day,buy):
    lot,tick=conditions(s,day)
    price=D(str(market.rows[s][day]["close"]))
    policy=POLICY["base"]
    estimate=price_for(price,tick,policy,buy=buy)
    fee=charge(estimate,lot,policy)
    gross=price*lot
    return float(gross/(lot*estimate+fee) if buy else (lot*estimate-fee)/gross)


def monthly(market):
    """Одинаковые интервалы между решениями. Отдельно от исполняемых заявок."""
    for row in market.f.selection(*PERIODS["all"]):
        a,b=row["day"],row["until"]
        row.update(after_leaders=None,after_uniform=None)
        if row["leaders"] is not None:
            f=market.f
            length=f.ids[b]-f.ids[a]
            changes={}
            for s in row["eligible"]:
                obs=common(f.changes[s],f.days,f.ids[b],length)
                gain=prod(1+x for x in obs)
                changes[s]=100*(gain*fee_factor(market,s,a,True)*fee_factor(market,s,b,False)-1)
            row.update(after_leaders=round(fmean(changes[s] for s in row["selected"]),6),
                       after_uniform=round(fmean(changes.values()),6))
        yield row
