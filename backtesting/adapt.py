"""H9. Эксперимент с капиталом поверх проверенного исполнения и учёта H8."""
from collections import Counter
from dataclasses import dataclass,replace
from math import isfinite

from trend_models.adapt import protect
from trend_models.structure import Config,MODELS as H8,budget


@dataclass(frozen=True)
class Plan(Config):
    policy: str = "learn"
    slots: int = 5
    weight: int = 18
    pool: float = .03
    filter: str = ""
    sector: int = 2
    frame: int = 0
    ranking: str = "breadth"


MAIN = Plan()
RULE = replace(MAIN,policy="rule")
STATIC = replace(MAIN,policy="constant")
MODELS = {
    "control":H8["control"],"own":H8["own"],"core":H8["core"],"five":H8["five"],
    "released":("H8 без резерва и повторов",replace(H8["core"][1],split=False,retry=0)),
    "directions":("H8 без резерва и лимитов сторон",replace(H8["rank"][1],dynamic=False)),
    "main":("H9 · адаптивный выбор",MAIN),
    "rule":("H9 · правило рынка",RULE),
    "rolling":("Ежегодное обновление",replace(MAIN,policy="rolling")),
    "learnSL":("Выбор SL и период по правилу",replace(MAIN,policy="learnSL")),
    "learnTime":("Стоп H8 и выбор периода",replace(MAIN,policy="learnTime")),
    "static":("Индивидуальные SL без переноса",STATIC),
    "pad":("Запас ещё 0,25 ATR",replace(STATIC,stop="pad")),
    "zone":("Альтернативная опора",replace(STATIC,stop="zone")),
    "pct":("Контроль 4% при лимитах H9",replace(STATIC,stop="pct")),
    **{"f"+str(frame):("Стоп H8 · "+label,replace(STATIC,frame=frame))
       for frame,label in ((4,"4Ч"),(8,"8Ч"),(24,"1Д"),(168,"1Н"))},
    "three":("Три места по 20%",replace(MAIN,slots=3,weight=20)),
    "twenty":("Пять мест по 20%",replace(MAIN,weight=20)),
    "relax":("Пять мест · общий риск 5%",replace(MAIN,pool=.05)),
    "rank7":("Баллы H7 при лимитах H9",replace(MAIN,ranking="quality")),
    "blend":("H9 + все ложные пробои",replace(MAIN,filter="all")),
    "buy":("H9 + пробои вверх",replace(MAIN,filter="buy")),
    "volume":("H9 + пробои с объёмом",replace(MAIN,filter="volume")),
    "depth":("H9 + глубина до 0,75 ATR",replace(MAIN,filter="depth")),
    "focused":("H9 + покупки с объёмом до 0,75 ATR",replace(MAIN,filter="focused")),
    "sweep":("Только ложный пробой",replace(MAIN,filter="only")),
    "cash":("H9 с RUONIA",replace(MAIN,carry=True)),
    "h7cash":H8["controlCash"],"h8cash":H8["coreCash"],
}
PRIMARY = ("control","core","main","rule","rolling","blend","sweep","focused","static")


def include(c,p):
    if not isinstance(p,Plan):
        return c["owner"]!="sweep" or bool(p.fb)
    if c["owner"]!="sweep":
        return p.filter!="only"
    shallow = c["prior_depth"] is not None and c["prior_depth"]<=.75
    volume = c["x"]["relative"]>=1.5
    return {"":False,"all":True,"only":True,"buy":c["side"]==1,"volume":volume,"depth":shallow,
            "focused":shallow and volume and c["side"]==1}[p.filter]


def resolve(c,plan):
    if plan.policy=="constant":
        return plan.stop,plan.frame
    decision = c["decision"]["rolling" if plan.policy=="rolling" else "fixed"]
    if plan.policy=="rule":
        return "own",decision["rule"]
    if plan.policy=="learnSL":
        return decision["stop"],decision["rule"]
    if plan.policy=="learnTime":
        return "own",decision["timing"]
    if plan.policy not in ("learn","rolling"):
        raise ValueError(plan.policy)
    return decision["stop"],decision["frame"]


def limits(c,plan,dd,nav,booked):
    """Ранее открытые позиции не высвобождают бюджет до фактического выхода."""
    if nav<=0 or not isfinite(nav) or booked<0:
        raise ValueError("Риск и капитал")
    mult = .25 if dd>=.15 else .5 if dd>=.08 or c["x"]["crisis"] else 1.
    name = "Четверть" if mult==.25 else "Половина" if mult==.5 else "Обычно"
    risk = min(.01*mult,max(0.,plan.pool-booked/nav))
    return name,plan.slots,plan.slots,plan.weight*mult,risk


def queue(market,items,held,plan,nav,cash,dd,*,residual=False):
    """Отбор и резервирование заканчиваются до проверки исполнения очереди."""
    used = set(held)
    sectors = Counter(pos["order"]["sector"] for pos in held.values())
    booked = sum(pos["order"]["risk"] for pos in held.values())
    available = max(booked,nav*plan.pool)
    sort = "priority" if plan.ranking=="breadth" else "base"
    result = []
    extra = any(t["order"]["owner"]=="sweep" for t in held.values()) if residual else False
    for raw in sorted(items,key=lambda c:(residual and c["owner"]=="sweep",-c[sort],c["symbol"],c["id"])):
        code,frame = resolve(raw,plan)
        c = dict(raw,follow=frame,initial=code,booked=booked)
        issuer,sector = c["issuer"],c["sector"]
        bars = market.tape[c["symbol"]][c["start"]]["bars"]
        opening = next((r[1] for r in bars if r[0]=="10:00"),None)
        b = budget(c,plan,opening,nav,cash,dd,protection=protect(c,code),
                   limits=limits(c,plan,dd,nav,booked))
        if issuer in used:
            b["why"] = "Эмитент занят"
        elif residual and extra and c["owner"]=="sweep":
            b["why"] = "Место пробоя занято"
        elif len(used)>=plan.slots:
            b["why"] = "Все места заняты"
        elif sectors[sector]>=plan.sector:
            b["why"] = "Лимит отрасли"
        elif b["risk"]<=0:
            b["why"] = "Общий риск"
        if b["why"]:
            b["n"] = 0
        else:
            cash -= b["reserve"]
            extra |= c["owner"]=="sweep"
            booked += b["unit"]*b["n"]
            used.add(issuer)
            sectors[sector] += 1
        if booked>available+.0001 or cash<-.001:
            raise ValueError("Превышен бюджет очереди")
        result.append((c,b,c[sort]))
    return result
