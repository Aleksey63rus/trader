"""H12. Основная гипотеза, равные входы, единый капитал и контрольные модели."""
from collections import defaultdict
from dataclasses import replace
import sys

from backtesting.adapt import MAIN, queue
from backtesting.pulse import Pulse, choose_frame
from backtesting.structure import account
from backtesting.transition import Transition, adjusted, captured
from research.adapt_study import audit, extended
from research.pulse_config import read, store
from research.pulse_mix import FULL, component
from research.rotation_mix import FEES, inputs
from research.rotation_study import PIVOTS, read as h10
from research.rotation_tape import tapes
from research.structure_study import breakdown
from research.transition_check import STUDY
from research.transition_config import read as h11
from research.transition_study import DIRECTIONS, Scenario, SIGNALS, simulate, variants
from trend_models.pulse_warning import validate

VOLUME = "86014a9c333348c30c05d2f1155d50ce626e34c26fcd1474f4939c349742423b"
MIX = "9e81d47170e5d1fa9f8f3bc1c631b15f930a7c57e5a6acd80a32d6b86a7c8494"
BASE = ("control","base","main","soft","fixed","gate8")
STOPS = ("pulse","late","exit")
LABELS = {
    "pulse":"H12 · запас и выбор выхода",
    "exit":"Только адаптивный выход",
    "late":"H12 · перенос после 1 R",
    "cap":"H12 · три места, до 15%, риск 2%",
    "annual":"Состав по предыдущим годам H9",
    "annualExit":"Ежегодный состав и правила H12",
    "core":"Канал и Средние",
    "noPL":"Четыре стратегии без PA Long",
    "dayOnePA":"Возврат в тот же день с PA",
    "dayTwoPA":"На втором баре с PA",
    "laterPA":"На 3–10-м баре с PA",
    "sourceOnly":"Тест · PA только на возврате",
    "testOnly":"Тест · PA только на тесте",
    "twice":"Тест · PA в обе даты",
    "neither":"Тест · без PA в обе даты",
    "warn":"Возврат с ранним предупреждением",
    "counter":"Против тренда · та же выборка",
    "counterWait":"Против тренда · после ожидания",
    "strong":"Возврат · не менее 3 признаков",
    "ready":"Два закрытия · не менее 4 баллов",
    "covered":"Возврат · есть часовая база",
    "spike":"Возврат · объём часа от 2×",
    "response":"Объём часа от 2× и реакция",
    "responsePA":"Реакция часа и PA",
    "unambiguous":"Реакция без гэпа и спорного порядка",
    "bothT":"Тест · есть часовая база",
    "testReaction":"Тест · объём часа от 2× и реакция",
    "coverage15":"Возврат · есть база 15М",
    "response15":"Возврат · реакция 15М от 2×",
    "reserveTwo":"H12 и возврат на втором баре в резерве",
}
BENCH = (*BASE,"return","one","two","multi","pa","local","localPA","test","testPA","held","wait")
KEEP = ("base","main","control","pulse","exit","late","annual","annualExit","reserveTwo",
        "two","dayTwoPA","response","testReaction","strong","ready","noPL")


def change(c, frame):
    # Ветвь stop всегда остаётся от исходного сигнала.
    return dict(c,decision={"fixed":dict(c["decision"]["fixed"],frame=frame)})


def grids(original, events, y, funds, vol, mix, forecast):
    key = y["cards"]
    regimes = {r["year"]:r["code"] for r in mix["roll"]}
    scenarios = {v.name:v for v in variants(original,events,y,funds) if v.name in BENCH}
    core = scenarios["base"].items
    annual = [c for c in core if component(c) in regimes.get(c["day"][:4],FULL)]
    assignment = {}
    for c in core:
        uid = c["id"]
        room = funds[uid]["net_room"]
        period,reason = choose_frame(key[uid],c["side"],room)
        assignment[uid] = dict(id=uid,day=c["day"],symbol=c["symbol"],owner=c["owner"],
            side=c["side"],net_room=room,frame=period,reason=reason,original=c["decision"]["fixed"]["frame"])
    def adapt(pool, soft=True):
        items = []
        for c in pool:
            a = assignment[c["id"]]
            order = adjusted(c,key[c["id"]],a["net_room"],soft=soft)
            items.append(change(order,a["frame"]))
        return items
    def scenario(name,rows):
        scenarios[name] = Scenario(name,list(rows))
    new = adapt(core)
    for name in ("pulse","late","cap"):
        scenario(name,new)
    scenario("exit",adapt(core,False))
    scenario("annual",annual)
    scenario("annualExit",adapt(annual))
    scenario("core",[c for c in core if component(c) in "MK"])
    scenario("noPL",[c for c in core if component(c)!="P"])
    scenario("reserveTwo",new+scenarios["two"].items)
    for name,k in [("dayOnePA","one"),("dayTwoPA","two"),("laterPA","multi")]:
        scenario(name,[c for c in scenarios[k].items if c["confirmation"]])
    ret = scenarios["return"].items
    test = scenarios["test"].items
    labels = {(True,False):"sourceOnly",(False,True):"testOnly",(True,True):"twice",(False,False):"neither"}
    mask = {q["id"]:labels[bool(q["source_pa"]),bool(q["test_pa"])] for q in y["tests"]}
    for k in labels.values():
        scenario(k,[c for c in test if mask[c["id"]]==k])
    samples = {(q["id"],q["stage"]):q for q in forecast["samples"]}
    def high(uid,stage):
        q = samples.get((uid,stage))
        return q and q["group"]==2
    early = {q["id"] for q in y["returns"] if q["warning"]}
    scenario("warn",[c for c in ret if c["id"] in early])
    scenario("counter",[c for c in ret if (c["id"],"t") in samples])
    scenario("counterWait",[c for c in scenarios["wait"].items if (c["source_id"],"t2") in samples])
    scenario("strong",[c for c in ret if high(c["id"],"t")])
    scenario("ready",[c for c in scenarios["wait"].items if high(c["source_id"],"t2")])
    table = {(r["id"],r["size"]):r for r in vol["rows"] if r["phase"] in ("return","test")}
    def condition(c,n=60):
        return table[c["id"],n]
    def reaction(c,n=60):
        r = condition(c,n)
        return r["spike"] and r["reaction"]
    scenario("covered",[c for c in ret if condition(c)["rvol"] is not None])
    scenario("spike",[c for c in ret if condition(c)["spike"]])
    scenario("response",[c for c in ret if reaction(c)])
    scenario("responsePA",[c for c in ret if reaction(c) and c["confirmation"]])
    scenario("unambiguous",[c for c in ret if reaction(c) and not (
        condition(c)["ambiguous"] or condition(c)["gap"])])
    scenario("bothT",[c for c in test if condition(c)["rvol"] is not None])
    scenario("testReaction",[c for c in test if reaction(c)])
    # Минутный отрезок ISS вне локальной базы выбран по последнему событию задним числом.
    # Не допускаем его к моделированию очереди.
    local = {r["symbol"] for r in vol["scope"] if r["local"]}
    scenario("coverage15",[c for c in ret if c["symbol"] in local and condition(c,15)["rvol"] is not None])
    scenario("response15",[c for c in ret if c["symbol"] in local and reaction(c,15)])
    if set(scenarios)!=set(LABELS)|set(BENCH):
        raise ValueError("Неверный состав опытов")
    return scenarios,assignment


def simulate_pulse(m,scenario,fee,dates,direction):
    name = scenario.name
    if name not in (*STOPS,"cap","annualExit","reserveTwo"):
        return simulate(m,scenario,fee,dates,direction)
    side = DIRECTIONS[direction]
    selected = [c for c in scenario.items if (not side or c["side"]==side) and dates[0]<=c["day"]
                and c.get("through",c["end"])<=dates[-1]]
    plan = replace(MAIN,weight=15,slots=3,pool=.02) if name=="cap" else MAIN
    tape = Pulse(m,name=="late")
    def planner(*args):
        return queue(*args,residual=name=="reserveTwo")
    a = account(tape,selected,dates,plan,fee,True,planner=planner)
    audit(name,a)
    for q in a["changes"]:
        q["extension"] = tape.evidence.get(q["id"],{}).get(q["active"])
        if q["center"]!="Вход" and not (q["extension"] and q["known"]<=q["extension"]<q["active"]):
            raise ValueError("Дата сопровождения")
    return dict(extended(a),**captured(a["trades"])),a,tape


PAIR = {"base":"H9","gate8":"H11 · 8Ч после экстремума","fixed":"Первоначальный стоп",
        "exit":"H12 · выбор выхода","late":"H12 · после 1 R"}


def matched(m,orders,fee,period,assignment):
    results = []
    for k in PAIR:
        tape = (Pulse(m,k=="late") if k in ("exit","late") else Transition(m,gate=k=="gate8"))
        for c in orders:
            uid = c["id"]
            frame = {"base":c["follow"],"gate8":8,"fixed":0}.get(k,assignment[uid]["frame"])
            z = tape.simulate(dict(c,follow=frame),fee,frame)
            results.append(dict(id=uid,period=period,tariff=fee,model=k,owner=c["owner"],
                entry=c["start"]+" "+c["tag"],price=c["px"],qty=c["quantity"],sl=c["sl"],
                symbol=c["symbol"],side=c["side"],risk=c["risk"],frame=frame,exit_price=z["price"],
                **{v:z[v] for v in ("exit","last","mfe","mae","peak","net","r","reason")}))
    return results


def paired_scores(rows):
    refs = {(q["period"],q["tariff"],q["id"]):q for q in rows if q["model"]=="base"}
    sets = defaultdict(list)
    for r in rows:
        control = refs[r["period"],r["tariff"],r["id"]]
        if any(control[k]!=r[k] for k in ("entry","price","sl","side","qty","risk")):
            raise ValueError("Изменён вход")
        r["difference"] = r["net"]-control["net"]
        for g in ("both","long" if r["side"]==1 else "short",component(r)):
            sets[r["period"],r["tariff"],r["model"],g].append(r)
    scores = []
    for (p,f,k,g), items in sets.items():
        delta = [q["difference"] for q in items]
        scores.append(dict(period=p,tariff=f,model=k,group=g,n=len(items),
            better=sum(d>0 for d in delta),worse=sum(d<0 for d in delta),
            delta=round(sum(delta),2),net=round(sum(q["net"] for q in items),2),**captured(items)))
    return scores


def verdict(scores):
    for p in ("C","all"):
        for f in FEES:
            lookup = lambda name:scores[f"{p}/{f}/both/{name}"]
            main = lookup("pulse")
            for k in ("control","base","main"):
                test = lookup(k)
                yield dict(period=p,tariff=f,reference=k,net=round(main["nav"]-test["nav"],2),
                    gain=round(main["pct"]-test["pct"],5),draw=round(main["dd"]-test["dd"],5),
                    passed=main["pct"]>test["pct"] and main["dd"]<=test["dd"])


def run(verify=False):
    data, mix = read("intraday",VOLUME),read("mix",MIX)
    old = h11("study",STUDY)
    y = h11("signals",SIGNALS)
    x = h10("pivots",PIVOTS)
    b,m,original = inputs()
    if tapes(m)[1]!=x["links"] or b["dates"]!=old["dates"] or old["source"]!=SIGNALS:
        raise ValueError("Срез H11")
    forecast = validate(y,data["rows"],b["dates"]["all"])
    plans, details, scores, curves, pairs, groups, checks = [],{},{},{},[],[],[]
    stress = []
    for f in FEES:
        cases,choice = grids(original,x["items"]+y["waits"],y,old["rooms"][f],data,mix,forecast)
        plans.extend(dict(tariff=f,**q) for q in choice.values())
        for p in ("C","all","2022","A","B"):
            for k,scenario in cases.items():
                for s in DIRECTIONS:
                    key = "/".join((p,f,s,k))
                    v,a,tape = simulate_pulse(m,scenario,f,b["dates"][p],s)
                    scores[key] = v
                    if k in BENCH:
                        if old["scores"][key]!=v:
                            raise ValueError("Отличие H11 "+key)
                        checks.append(key)
                    if s!="both" or p not in ("C","all"):
                        continue
                    if k in KEEP:
                        groups.extend(breakdown(key,a["trades"]))
                        curves[key] = a["curve"]
                        if k in ("pulse","base","main","late","reserveTwo","annualExit","two","response"):
                            details[key] = dict(trades=a["trades"],moves=a["changes"])
                            if k in ("pulse","reserveTwo"):
                                details[key]["orders"] = a["decisions"]
                    if k in ("base","pulse","noPL"):
                        totals = defaultdict(float)
                        for t in a["trades"]:
                            totals[t["symbol"]] += t["net"]
                        for symbol in sorted(totals,key=lambda z:-abs(totals[z]))[:3]:
                            subset = Scenario(k,[c for c in scenario.items if c["symbol"]!=symbol])
                            stressed = simulate_pulse(m,subset,f,b["dates"][p],"both")[0]
                            stress.append(dict(account=key,test="без "+symbol,**stressed))
                        if p=="C":
                            for year in ("2024","2025","2026"):
                                single = [d for d in b["dates"][p] if d.startswith(year)]
                                trial = simulate_pulse(m,scenario,f,single,"both")[0]
                                stress.append(dict(account=key,test=year,**trial))
                    if k=="base":
                        block = matched(m,tape.filled,f,p,choice)
                        if {q["id"]:q["net"] for q in block if q["model"]=="base"}!={
                                q["id"]:q["net"] for q in a["trades"]}:
                            raise ValueError("Контрольный выход H9 изменён")
                        pairs.extend(block)
            print(f,p,len(scores),len(checks),flush=True)
    labels = {k:old["labels"][k] for k in BENCH}|LABELS
    summary = paired_scores(pairs)
    common = {(q["period"],q["fee"],q["id"],q["model"]):q for q in old["pairs"]}
    for q in pairs:
        if q["model"] not in ("base","fixed","gate8"):
            continue
        prior = common[q["period"],q["tariff"],q["id"],q["model"]]
        if any(prior[k]!=q[k] for k in ("entry","price","qty","exit","exit_price","net","sl","mfe")):
            raise ValueError("Отличие на парном входе H11")
    if len(scores)!=30*len(labels) or len(checks)!=len(BENCH)*30 or len(pairs)!=10830:
        raise ValueError(("Число проверок",len(pairs),len(scores)))
    store("study",dict(reference=STUDY,volume=VOLUME,mix=MIX,scores=scores,labels=labels,
          choices=plans,groups=groups,details=details,paired=summary,pairs=pairs,stress=stress,
          forecast=forecast,curves=curves,dates=b["dates"],checks=checks,
          verdict=list(verdict(scores)),pair_names=PAIR),verify)


if __name__=="__main__":
    run("--verify" in sys.argv)
