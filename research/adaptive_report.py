"""Приёмка H5-A. Оценки по одной позиции и по счёту с одинаковой бронью мест."""
from collections import Counter,defaultdict
from datetime import date
import json
import zlib
import sys
import numpy as np

from market_data.snapshots import digest,encode
from research.adaptive_data import HOME,PROTOCOL,FIELDS,GROUPS
from research.adaptive_study import split,reserve,forecast,SOURCE
from research.m1 import save
from trend_models.adaptive_exit import STOPS,EXITS,PAIRS,LIBRARY,CONTROL,utility,plan

PATHS="7390373acfc177db43a5173fdf9b0588f21dff5f875bbaac098e1f3b7b7ef2dd"
MODELS={"constant":"Контроль · 4% и 1R","trained":"Одно правило из обучения","rule":"Правила",
        "classifier":"Классификатор","regression":"Прогноз R","ml":"Прогноз полезности","hybrid":"Гибрид"}
TRIALS=5000
SEED=30122026


def label(i):
    a,b=LIBRARY[i]
    return STOPS[a]+" · "+EXITS[b]


def number(x):
    return round(float(x),7)


def average(xs):
    return number(np.mean(xs)) if len(xs) else None


def ratio(x,y):
    return number(x/y) if y else None


def load():
    doc=json.loads(zlib.decompress((HOME/"all_paths.z").read_bytes()))
    if (digest(doc)!=PATHS or doc["source"]!=SOURCE or doc["methods"]!=list(map(list,LIBRARY))
            or doc["censored"] or len({x["id"] for x in doc["cases"]})!=len(doc["cases"])):
        raise ValueError("Другая выборка")
    return doc


def portfolio(cases,items,indices,dates):
    # Места зарезервированы до окончания общего горизонта независимо от скорости выхода.
    change=np.zeros(len(dates))
    usage=np.zeros(len(dates))
    rows={d:i for i,d in enumerate(dates)}
    for i in indices:
        x,t=cases[i],items[i]
        start=rows[x["start"]]
        span=slice(start,start+len(t["marks"]))
        change[span]+=np.diff([0,*t["marks"]])
        usage[span]+=x["quantity"]*x["px"]
    equity=100000+change.cumsum()
    if np.min(equity)<=0 or np.max(usage)>60000.01 or abs(sum(items[i]["net"] for i in indices)+100000-equity[-1])>.01:
        raise ValueError("Проверка капитала")
    returns=change/np.r_[100000,equity[:-1]]
    years=(date.fromisoformat(dates[-1])-date.fromisoformat(dates[0])).days/365.25
    cagr=(equity[-1]/100000)**(1/years)-1
    dd=max(1-equity/np.maximum.accumulate(np.r_[100000,equity])[1:])
    return dict(portfolio_n=len(indices),capital=round(float(equity[-1]),2),total=round(float(equity[-1]-100000),2),
        cagr=number(cagr*100),dd=number(dd*100),calmar=ratio(cagr,dd),usage=number(usage.mean()/1000),
        sharpe=ratio(returns.mean()*252**.5,returns.std()),
        sortino=ratio(returns.mean()*252**.5,np.sqrt(np.mean(np.minimum(returns,0)**2)))),equity


def assess(cases,items,indices,dates):
    r=np.array([x["r"] for x in items])
    pnl=np.array([x["net"] for x in items])
    cost=np.array([(x["fee"]+x["borrow"])/(x["risk"]*c["quantity"]) for x,c in zip(items,cases)])
    worse=np.array([2*x["turn"]/(x["risk"]*c["quantity"]) for x,c in zip(items,cases)])
    mfe=np.array([x["mfe"] for x in items])
    gross=np.array([x["gross"]/(x["risk"]*c["quantity"]) for x,c in zip(items,cases)])
    # Общий ценовой край всех ветвей используется только для диагностики.
    high=np.array([max(o["mfe"]*o["risk"] for o in c["outcomes"]) for c in cases])
    before=np.array([o["mfe"]*o["risk"] for o in items])
    won=pnl[pnl>0]
    lost=pnl[pnl<0]
    by_date,equity=portfolio(cases,items,indices,dates)
    ordered=np.sort(r)
    return dict(n=len(items),win=number(100*np.mean(pnl>0)),mean_r=average(r),median_r=number(np.median(r)),
        expected_cash=average(pnl),avg_win=average(won),avg_loss=average(lost),sum_net=number(sum(pnl)),
        win_median=number(np.median(won)) if len(won) else None,loss_median=number(np.median(lost)) if len(lost) else None,
        profit_factor=ratio(won.sum(),-lost.sum()),u=average(utility(r)),mae=average([x["mae"] for x in items]),
        mfe=average(mfe),capture=ratio(gross.sum()*100,mfe.sum()),early=ratio(100*(high-before).sum(),high.sum()),
        held=average([x["days"] for x in items]),sl=average([100*(x["reason"]=="SL") for x in items]),
        tp=average([100*(x["reason"]=="TP") for x in items]),
        secured=ratio(sum(x["net"] for x in items if x["protected"])*100,won.sum()),
        low=number(min(r)),p05=number(np.quantile(r,.05)),p25=number(np.quantile(r,.25)),
        p75=number(np.quantile(r,.75)),p95=number(np.quantile(r,.95)),high=number(max(r)),
        top5=number(ordered[-5:].sum()),bottom5=number(ordered[:5].sum()),no_best5=average(ordered[:-5]),
        cost2=average(r-cost),slip2=average(r-worse),**by_date),equity


def holm(values):
    order=np.argsort(values)
    out=np.zeros(len(values))
    prev=0
    for r,i in enumerate(order):
        prev=max(prev,min(1,(len(order)-r)*values[i]))
        out[i]=prev
    return out


def paired(test,changes):
    """Повторно выбираем кварталы целиком, сохраняя общие шоки и парность."""
    blocks=defaultdict(list)
    for i,t in enumerate(test):
        blocks[(t["day"][:4],(int(t["day"][5:7])-1)//3)].append(i)
    groups=list(blocks.values())
    n=len(groups)
    samples=np.random.default_rng(SEED).integers(0,n,(TRIALS,n))
    sums=np.array([changes[ix].sum(axis=0) for ix in groups])
    counts=np.array(list(map(len,groups)))
    sim=sums[samples].sum(axis=1)/counts[samples].sum(axis=1)[:,None]
    means=changes.mean(axis=0)
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    null=sim-means
    p=((null>=means).sum(axis=0)+1)/(TRIALS+1)
    adj=holm(p)
    maximum=(1+np.sum(np.max(null,axis=1)>=max(means)))/(TRIALS+1)
    return [dict(delta=number(v),lo=number(a),hi=number(b),p=number(q),holm=number(j))
            for v,a,b,q,j in zip(means,lo,hi,p,adj)],number(maximum),n


def mc(cases,items,index):
    # Перестановка целых сделок только на общей брони. Диагностика порядка закрытий.
    pnl=np.array([items[i]["net"] for i in index])
    random=np.random.default_rng(SEED).integers(0,2**50,(TRIALS,len(pnl)))
    paths=pnl[np.argsort(random,axis=1)]
    nav=np.column_stack([np.zeros(TRIALS),paths.cumsum(axis=1)])+100000
    dd=np.max(1-nav/np.maximum.accumulate(nav,axis=1),axis=1)*100
    return dict(median=number(np.median(dd)),p95=number(np.quantile(dd,.95)),p99=number(np.quantile(dd,.99)))


def predict(train,test):
    prediction=forecast(train,test)
    choices={m:np.array([x[m] for x in prediction]) for m in MODELS}
    return prediction,choices


def score(test,choices):
    r=np.array([c["r"] for c in test])
    return {m:r[np.arange(len(test)),sel] for m,sel in choices.items()}


def brief(cases,values):
    return {m:dict(r=average(a),u=average(utility(a)),n=len(cases),
                better=number(np.mean(a>values["constant"]))) for m,a in values.items()}


def conditions():
    return {"Сильный тренд":lambda x:x["adx"]>=25 and x["trend"]>0,
        "Боковой рынок":lambda x:x["calm"],"Рост рынка":lambda x:x["bull"],
        "Снижение рынка":lambda x:x["bear"],"Высокая волатильность":lambda x:x["atrp"]>=.03,
        "Низкая волатильность":lambda x:x["atrp"]<.02,"Сильный импульс":lambda x:x["impulse"]>=1,
        "Возврат за границу":lambda x:x["falsebreak"],"Разворот PA":lambda x:x["pa"],
        "Тренд выше средней":lambda x:x["ma"]>0 and x["strength"]>0,
        "Покупки":lambda x:x["side"]>0,"Шорты":lambda x:x["side"]<0,
        "Кризис":lambda x:x["crisis"],"Сжатие":lambda x:x["squeeze"]<.8}


def segments(cases,methods):
    output=[]
    for name,f in conditions().items():
        ix=np.array([bool(f(t["x"])) for t in cases])
        if not ix.any():
            continue
        delta=methods["hybrid"][ix]-methods["constant"][ix]
        output.append(dict(name=name,n=int(ix.sum()),control=average(methods["constant"][ix]),
                rule=average(methods["rule"][ix]),hybrid=average(methods["hybrid"][ix]),delta=average(delta)))
    return output


def diagnostics(train,test,pred,methods):
    y=methods["hybrid"]
    effects=[]
    for name,names in GROUPS.items():
        include=names.split()
        others=[k for k in FIELDS if k not in include]
        row=dict(group=name)
        for fields,k in ((include,"alone"),(others,"without")):
            sub=forecast(train,test,fields)
            row[k]=average([a["r"][o["ml"]] for a,o in zip(test,sub)])
        row["added"]=number(methods["ml"].mean()-row["without"])
        effects.append(row)
    aux=np.array([a["aux"] for a in test])
    fit=np.array([a["aux"] for a in pred])
    intercept=np.mean([a["aux"] for a in train],axis=0)
    errs=np.abs(aux-fit)
    naive=np.abs(aux-intercept)
    expected=np.array([a["expected"] for a in pred])
    rates=np.array([a["win_frequency"] for a in pred])
    reference=average([x["r"][CONTROL]>0 for x in train])
    return dict(groups=effects,mfe=average(errs[:,0]),mae=average(errs[:,1]),
        naive_mfe=average(naive[:,0]),naive_mae=average(naive[:,1]),
        brier=average((aux[:,2]-fit[:,2])**2),naive_brier=average((aux[:,2]-intercept[2])**2),
        win_brier=average(((y>0)-rates)**2),naive_win=average(((y>0)-reference)**2),
        error=average(abs(expected-y)),naive_error=average(abs(y-np.mean([q["r"][CONTROL] for q in train]))),
        sensitivity={str(k):average([a["r"][o["hybrid"]] for a,o in zip(test,forecast(train,test,FIELDS,k))])
                     for k in (25,30,35)})


def review(doc):
    cases=doc["cases"]
    train,test=split(cases,2024,2026)
    earlier,valid=split(cases,2021,2023)
    validation=brief(valid,score(valid,predict(earlier,valid)[1]))
    by_year=[]
    for year in range(2021,2027):
        past,future=split(cases,year,year)
        wf=score(future,predict(past,future)[1])
        by_year.append(dict(year=year,learn=len(past),n=len(future),last=past[-1]["end"],
                            **{name:average(z) for name,z in wf.items()}))
    prediction,choices=predict(train,test)
    methods=score(test,choices)
    diag=diagnostics(train,test,prediction,methods)
    selected=reserve(test)
    cal=[d for d in doc["days"] if d>="2024-01-01"]
    metric,curves,draws={}, {}, {}
    all_choices={str(n):np.full(len(test),n) for n in range(len(LIBRARY))}
    all_choices.update(choices)
    checks=[]
    for name,which in all_choices.items():
        outcomes=[x["outcomes"][k] for x,k in zip(test,which)]
        row,curve=assess(test,outcomes,selected,cal)
        pre=average([t["r"][int(name)] for t in earlier]) if name.isdigit() else None
        val=average([t["r"][int(name)] for t in valid]) if name.isdigit() else validation[name]["r"]
        row.update(name=MODELS.get(name) or label(int(name)),validation=val,learn=pre)
        if name in MODELS:
            curves[name]=np.round(curve,4).tolist()
            draws[name]=mc(test,outcomes,selected)
        metric[name]=row
        if name not in ("constant",str(CONTROL)):
            checks.append(name)
    all_r=score(test,all_choices)
    differences=np.column_stack([all_r[m]-methods["constant"] for m in checks])
    deltau=np.column_stack([utility(all_r[m])-utility(methods["constant"]) for m in checks])
    bands,chance,blocks=paired(test,differences)
    robust,_,_=paired(test,deltau)
    for name,r,u in zip(checks,bands,robust):
        metric[name].update(**r,u_lo=u["lo"],u_hi=u["hi"],u_holm=u["holm"])
    decisions=[]
    for i,(x,pred) in enumerate(zip(test,prediction)):
        winner=pred["hybrid"]
        out=x["outcomes"][winner]
        ref=x["outcomes"][CONTROL]
        proposal=plan(x["id"],x["side"],x["levels"]["close"],x["lot"],x["tick"],1000,100000,
                      x["x"],x["levels"],winner)
        # Предварительное количество информационное. Реализован одинаковый общий размер опыта.
        decisions.append(dict(id=x["id"],ticker=x["symbol"],signal=x["day"],entry=x["start"]+" 11:00",
            owner=x["owner"],side=x["side"],qty=x["quantity"],price=x["px"],selected=i in selected,
            train_before=pred["cutoff"],k=pred["neighbors"],rule=pred["rule"],ml=pred["ml"],hybrid=winner,
            method=label(winner),stop=out["sl"],risk=number(out["risk"]*x["quantity"]),
            expected=number(pred["expected"]),local_win=number(pred["win_frequency"]),
            predicted_mfe=number(pred["aux"][0]),predicted_mae=number(pred["aux"][1]),
            hit_frequency=number(pred["aux"][2]),exit=out["exit"],reason=out["reason"],close=out["price"],
            pnl=out["net"],r=out["r"],base_r=ref["r"],base_net=ref["net"],
            delta=number(out["r"]-ref["r"]),plan=proposal))
    bysymbol=[]
    for s in sorted({x["symbol"] for x in test}):
        take=np.array([x["symbol"]==s for x in test])
        diff=methods["hybrid"]-methods["constant"]
        bysymbol.append(dict(symbol=s,n=int(take.sum()),delta=average(diff[take]),without=average(diff[~take])))
    delta=np.sort(methods["hybrid"]-methods["constant"])
    counts=Counter((x["symbol"],x["day"]) for x in cases)
    if set(counts.values())!={1}:
        raise ValueError("Дубли входа")
    return dict(protocol=PROTOCOL,matrix=PATHS,labels=[label(i) for i in range(len(LIBRARY))],
        groups=GROUPS,models=MODELS,validation=validation,wf=by_year,stats=metric,curves=curves,dates=cal,
        monte=draws,tests=len(checks),seed=SEED,trials=TRIALS,quarters=blocks,chance=chance,
        next=diag,choices=decisions,symbols=bysymbol,segments=segments(test,methods),
        counts=dict(train=len(earlier),validation=len(valid),refit=len(train),test=len(test),
                    portfolio=len(selected),long=sum(c["side"]==1 for c in test),symbols=len(bysymbol),
                    full=len(cases),rejected=doc["excluded"],censored=len(doc["censored"])),
        without_top_five=average(delta[:-5]),trained=prediction[0]["trained"],
        more=int((delta>0).sum()),less=int((delta<0).sum()),equal=int((delta==0).sum()))


if __name__=="__main__":
    obj=review(load())
    body=encode(obj)
    if "--verify" not in sys.argv:
        save(HOME/"results.json",body)
    if (HOME/"results.json").read_bytes()!=body:
        raise ValueError("Изменился результат H5-A")
    print("OK",digest(obj),obj["counts"])
