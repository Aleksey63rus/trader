"""H11. Сопоставимые счета H7–H10, портфель, механизмы по отдельности и парный выход."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
import sys

from backtesting.adapt import MAIN, MODELS, queue
from backtesting.structure import account, batch
from backtesting.transition import Transition, adjusted, captured, room
from research.adapt_study import audit, extended
from research.rotation_config import STUDY as H10
from research.rotation_mix import inputs, prior, FEES
from research.rotation_study import read as h10, PIVOTS
from research.rotation_tape import tapes
from research.structure_study import breakdown
from research.transition_config import read, store
from trend_models.transition import FRAMES

SIGNALS = "a67b54f97b0b4ac359eb364bafebe6572720c9257550b1c439e917c5500900b9"
DIRECTIONS = {"both":0, "long":1, "short":-1}
KEEP = ("control","base","main","soft","hard","aligned","gate8","early","reserve",
        "return","pa","testPA","heldPA","close","flip","localPA","volumePA")
TRAIL = {**{"trail"+str(k):k for k in (4,8,24)}, **{"gate"+str(k):k for k in (4,8,24)},
         "fixed":0,"main":8}
LABELS = {
    "control":"H7 · исходная защита 4%", "base":"H9 · четыре стратегии",
    "main":"H11 · согласие, запас, перенос 8Ч",
    "w1":"H9 · по недельному тренду", "d1":"H9 · по дневному тренду",
    "h8":"H9 · по тренду 8Ч", "h4":"H9 · по тренду 4Ч",
    "aligned":"H9 · перевес от двух интервалов", "four":"H9 · согласны все четыре",
    "bonus":"H9 · приоритет по тренду", "soft":"H9 · штраф за запас ниже 3R",
    "hard":"H9 · только известный запас от 3R", "fixed":"H9 · без переноса",
    "trail4":"H9 · фрактал 4Ч", "trail8":"H9 · фрактал 8Ч", "trail24":"H9 · фрактал 1Д",
    "gate4":"H9 · новый экстремум 4Ч", "gate8":"H9 · новый экстремум 8Ч",
    "gate24":"H9 · новый экстремум 1Д", "early":"H9 · выход без импульса",
    "return":"Возврат H10", "pa":"Возврат с PA", "high":"Возврат с объёмом от 1,5",
    "volumePA":"PA, объём от 1 и сильное закрытие",
    "one":"Возврат на первом баре", "two":"Возврат на втором баре",
    "multi":"Возврат на 3–10-м баре", "clean":"3–10 баров с промежутком за уровнем",
    "shortATR":"Один бар до 0,3 короткого диапазона", "atr14":"Один бар до 0,3 ATR14",
    "wait":"Ожидание двух дней", "held":"Ожидание и удержание", "waitPA":"Ожидание с PA",
    "heldPA":"Удержание и PA на возврате", "heldVolume":"Удержание, PA и объём возврата от 1,5",
    "test":"Повторный тест H10", "testPA":"Тест с PA на возврате или тесте",
    "quiet":"Тест с PA и меньшим объёмом", "testRoom":"Тест с PA и запасом от 3R",
    "local":"Локальный пробой H9", "localPA":"Локальный пробой с PA",
    "reserve":"H9 и тест с PA в резерве", "close":"H9 · выход по удержанию с PA",
    "flip":"H9 · переворот по удержанию с PA",
}
REFERENCE = {"return":"recover", "pa":"recoverPA", "test":"test", "testPA":"testPA",
             "local":"local", "localPA":"localPA"}


@dataclass
class Scenario:
    name: str
    items: list
    events: tuple = ()


def variants(original, new, y, rooms):
    cards = y["cards"]
    def context(c):
        return cards[c["id"]]
    def space(c):
        return rooms[c["id"]]["net_room"]
    def enough(c):
        return space(c) is not None and space(c) >= 3
    def pa(c):
        return c["confirmation"]

    base = [c for c in original if c["owner"]!="sweep"]
    local = [c for c in original if c["owner"]=="sweep"]
    rec = [c for c in new if c["kind"]=="return"]
    tests = [c for c in new if c["kind"]=="test"]
    wait = [c for c in new if c["kind"]=="wait"]
    held = [c for c in wait if c["held"]]
    confirmed = [c for c in held if pa(c)]
    repeat = [c for c in tests if pa(c)]
    meta = {e["id"]:e for e in y["returns"]}
    bytest = {e["id"]:e for e in y["tests"]}
    simple = [c for c in rec if context(c)["group"]==1]
    multi = [c for c in rec if context(c)["group"]>=3]
    for k in ("control","base","early"):
        yield Scenario(k,base)
    for k in FRAMES:
        yield Scenario(k,[c for c in base if context(c)[k]==c["side"]])
    yield Scenario("aligned",[c for c in base if context(c)["aligned"]])
    yield Scenario("four",[c for c in base if context(c)["yes"]==4])
    yield Scenario("hard",[c for c in base if enough(c)])
    for k in ("main","soft","bonus"):
        yield Scenario(k,[adjusted(c,context(c),space(c),bonus=k!="soft",soft=k!="bonus") for c in base])
    for k in TRAIL:
        if k!="main":
            yield Scenario(k,base)
    yield Scenario("return",rec)
    yield Scenario("pa",[c for c in rec if pa(c)])
    yield Scenario("high",[c for c in rec if context(c)["volume"]>=1.5])
    yield Scenario("volumePA",[c for c in rec if pa(c) and context(c)["volume"]>=1
                               and context(c)["location"]>=.75])
    yield Scenario("one",simple)
    yield Scenario("two",[c for c in rec if context(c)["group"]==2])
    yield Scenario("multi",multi)
    yield Scenario("clean",[c for c in multi if meta[c["id"]]["outside"]])
    for name,field in (("shortATR","short_depth"),("atr14","atr_depth")):
        yield Scenario(name,[c for c in simple if meta[c["id"]][field] is not None
                            and meta[c["id"]][field]<=.3])
    yield Scenario("wait",wait)
    yield Scenario("held",held)
    yield Scenario("waitPA",[c for c in wait if pa(c)])
    yield Scenario("heldPA",confirmed)
    yield Scenario("heldVolume",[c for c in confirmed if cards[c["source_id"]]["volume"]>=1.5])
    yield Scenario("test",tests)
    yield Scenario("testPA",repeat)
    yield Scenario("quiet",[c for c in repeat if context(c)["volume"]<bytest[c["id"]]["return_vol"]])
    yield Scenario("testRoom",[c for c in repeat if enough(c)])
    yield Scenario("local",local)
    yield Scenario("localPA",[c for c in local if context(c)["pa"]])
    yield Scenario("reserve",base+repeat)
    for k in ("close","flip"):
        yield Scenario(k,base,tuple(confirmed))


def simulate(m, scenario, fee, dates, direction):
    name = scenario.name
    side = DIRECTIONS[direction]
    def inside(c):
        return dates[0]<=c.get("origin_day",c["day"]) and c.get("through",c["end"])<=dates[-1]
    selected = [c for c in scenario.items if (not side or c["side"]==side) and inside(c)]
    events = [c for c in scenario.events if inside(c)]
    tape = Transition(m,events,flip=name=="flip",gate=name.startswith("gate") or name=="main",
                      early=name=="early")
    plan = MODELS["control"][1] if name=="control" else MAIN
    planner = batch if name=="control" else partial(queue,residual=name=="reserve")
    if name in TRAIL:
        # Разрешено менять лишь период сопровождения, исходный стоп фиксирован.
        selected = [dict(c,decision={"fixed":dict(c["decision"]["fixed"],frame=TRAIL[name])})
                    for c in selected]
    a = account(tape,selected,dates,plan,fee,True,planner=planner,after_close=tape.after_close)
    audit(name,a)
    tape.reconcile(a)
    if side and any(t["side"]!=side for t in a["trades"]):
        raise ValueError("Встречная сделка на раздельном счёте")
    if a["trades"] and name=="main" and any(t["frame"]!=8 for t in a["trades"]):
        raise ValueError("Период H11")
    for q in a["changes"]:
        q["extension"] = tape.evidence.get(q["id"],{}).get(q["active"])
    result = dict(extended(a),**captured(a["trades"]),closed_turns=len(tape.log),
                  flips=sum("reverse_net" in r for r in tape.log))
    return result,a,tape

def paired(m, orders, fee, period):
    """Меняется только правило после покупки/продажи. Маржа повторно не распределяется."""
    for name,frame in [("base",None),("early",None),*((k,v) for k,v in TRAIL.items() if k!="main")]:
        tape = Transition(m,gate=name.startswith("gate"),early=name=="early")
        for c in orders:
            follow = c["follow"] if frame is None else frame
            result = tape.simulate(dict(c,follow=follow),fee,follow)
            yield dict(period=period, fee=fee, id=c["id"], model=name, owner=c["owner"],
                       side=c["side"], symbol=c["symbol"], entry=c["start"]+" "+c["tag"],
                       price=c["px"], qty=c["quantity"], risk=c["risk"], sl=c["sl"], frame=follow,
                       steps=len(result["changes"])-1, exit_price=result["price"],
                       **{k:result[k] for k in ("exit","net","last","peak","mfe","mae","r","reason")})


def run(verify=False):
    y = read("signals",SIGNALS)
    x = h10("pivots",PIVOTS)
    benchmarks = h10("study",H10)
    old = prior()
    b,m,original = inputs()
    if tapes(m)[1] != x["links"] or b["dates"] != benchmarks["dates"]:
        raise ValueError("Несогласованный календарь")
    new = x["items"] + y["waits"]
    scores, rooms, grids, details, curves = {}, {}, {}, {}, {}
    pairs, turns, stress, groups, verified = [], [], [], [], []
    for fee in FEES:
        rooms[fee] = {c["id"]:room(c,y["cards"][c["id"]],m.tape[c["symbol"]][c["start"]]["bars"],fee)
                      for c in original+new}
        grids[fee] = {v.name:v for v in variants(original,new,y,rooms[fee])}
        if set(grids[fee]) != set(LABELS):
            raise ValueError("Список вариантов")
    for p in ("C","all","2022","A","B"):
        dates = b["dates"][p]
        for fee in FEES:
            for name, scenario in grids[fee].items():
                # Изолированный счёт принципиально не может открыть противоположную сторону.
                for side in (("both",) if name=="flip" else DIRECTIONS):
                    key = "/".join((p,fee,side,name))
                    score,a,tape = simulate(m,scenario,fee,dates,side)
                    scores[key] = score
                    groups.extend(breakdown(key,a["trades"]))
                    expected = None
                    if name in ("base","control"):
                        expected = old.get("/".join((p,fee,side,"main" if name=="base" else "control")))
                    if name in REFERENCE and side=="both":
                        xref = benchmarks["scores"]["/".join((p,fee,REFERENCE[name]))]
                        expected = {k:v for k,v in xref.items() if k in score}
                    if expected:
                        if expected != {k:score[k] for k in expected}:
                            raise ValueError(("Отличие контроля", key,
                                {k:(v,score[k]) for k,v in expected.items() if v!=score[k]}))
                        verified.append(key)
                    if side != "both":
                        continue
                    turns.extend(dict(account=key,**row) for row in tape.log)
                    if p not in ("C","all"):
                        continue
                    if fee=="investor":
                        curves[key] = a["curve"]
                        details[key] = {"trades":a["trades"], "changes":a["changes"]}
                        if name in KEEP:
                            details[key]["decisions"] = a["decisions"]
                    if name=="base":
                        block = list(paired(m,tape.filled,fee,p))
                        matched = {q["id"]:q["net"] for q in block if q["model"]=="base"}
                        if matched != {q["id"]:q["net"] for q in a["trades"]}:
                            raise ValueError("Непарные сделки")
                        pairs.extend(block)
                    if name in ("base","main","control"):
                        by_symbol = defaultdict(float)
                        for t in a["trades"]:
                            by_symbol[t["symbol"]] += t["net"]
                        exclude = sorted(by_symbol,key=lambda s:-abs(by_symbol[s]))[:3]
                        for s in sorted(set(exclude+["PLZL"])):
                            trial = Scenario(name,[q for q in scenario.items if q["symbol"]!=s])
                            extra = simulate(m,trial,fee,dates,"both")[0]
                            stress.append(dict(account=key, test="без "+s, **extra))
                        if p=="C":
                            for yr in ("2024","2025","2026"):
                                block = [d for d in dates if d.startswith(yr)]
                                extra = simulate(m,scenario,fee,block,"both")[0]
                                stress.append(dict(account=key,test=yr,**extra))
            print(p,fee,len(scores),len(verified),flush=True)
    if len(scores)!=5*len(FEES)*(len(LABELS)*3-2) or len(verified)!=96:
        raise ValueError(("Счета",len(scores),len(verified)))
    store("study",dict(scores=scores,rooms=rooms,details=details,curves=curves,turns=turns,
          groups=groups,verified=verified,stress=stress,pairs=pairs,dates=b["dates"],labels=LABELS,
          source=SIGNALS,omitted=x["missing"]),verify)


if __name__ == "__main__":
    run("--verify" in sys.argv)
