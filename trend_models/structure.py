"""H8. Правила очереди, защиты и ограничения капитала по известному срезу."""
from dataclasses import dataclass,replace
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR
from trend_models.selection import score, OWNERS

LABELS = {**OWNERS,"sweep":"Ложный пробой"}
RULES = {"channel":"Минимум 5 дней − 0,25 ATR","average":"Опора 1Д − 0,5 ATR",
         "pullback":"Максимум отбоя + шаг","pa_turn":"За свечой PA на два шага",
         "sweep":"За пробойной свечой на два шага"}


@dataclass(frozen=True)
class Config:
    stop: str = "own"
    ranking: str = "quality"
    dynamic: bool = False
    split: bool = False
    retry: int = 0
    fb: int = 0
    only: str = ""
    carry: bool = False
    instant: bool = False
    reclaim: bool = False
    buy_sweeps_only: bool = False


CORE = Config(ranking="breadth",dynamic=True,split=True,retry=8)
MODELS = {
    "control":("H7 · 4% и IMOEX",Config(stop="pct")),
    "atr":("2 ATR для всех",Config(stop="atr")),
    "own":("Стопы по стратегиям",Config()),
    **{"stop_"+m:("Замена SL · "+OWNERS[m],Config(only=m)) for m in OWNERS},
    "split":("Резерв 30% без повтора",Config(split=True)),
    "retry4":("Повтор по 4Ч",Config(split=True,retry=4)),
    "retry8":("Повтор по 8Ч",Config(split=True,retry=8)),
    "retryDay":("Повтор по 1Д",Config(split=True,retry=24)),
    "reclaim4":("Повтор выше вчерашнего максимума · 4Ч",Config(split=True,retry=4,reclaim=True)),
    "reclaim8":("Повтор выше вчерашнего максимума · 8Ч",Config(split=True,retry=8,reclaim=True)),
    "rank":("Расширенный приоритет",Config(ranking="breadth")),
    "dynamic":("Переменная загрузка",Config(dynamic=True)),
    "core":("H8 · четыре стратегии",CORE),
    "noRetry":("H8 без повтора",replace(CORE,retry=0)),
    "noRank":("H8 без новых баллов",replace(CORE,ranking="quality")),
    "noLimits":("H8 с прежними лимитами",replace(CORE,dynamic=False)),
    "coreCash":("H8 с доходом на остаток",replace(CORE,carry=True)),
    "controlCash":("H7 с доходом на остаток",Config(stop="pct",carry=True)),
    "fb4":("Ложный пробой · 4Ч",Config(fb=4,only="sweep")),
    "fb8":("Ложный пробой · 8Ч",Config(fb=8,only="sweep")),
    "fbDay":("Ложный пробой · 1Д",Config(fb=24,only="sweep")),
    "touch":("Пробой · исполнение при касании",Config(fb=8,only="sweep",instant=True)),
    "five":("H8 + ложный пробой",replace(CORE,fb=8)),
    "fiveCash":("Пять стратегий и остаток",replace(CORE,fb=8,carry=True)),
    "buyDay":("H8 + пробой только вверх · 1Д",replace(CORE,fb=24,buy_sweeps_only=True)),
}


def snap(value,tick,side):
    unit = D(str(tick))
    return float((D(str(value))/unit).to_integral_value(
        rounding=ROUND_FLOOR if side>0 else ROUND_CEILING)*unit)


def level(c,config):
    """None — только для контрольной ветви с её формулой от исполнения."""
    owner,side,l = c["owner"],c["side"],c["levels"]
    tick = D(str(c["tick"]))
    x = lambda key:D(str(l[key]))
    if c.get("parent"):
        return snap(D(str(c["support"]))-side*2*tick,tick,side),"Новая опора"
    if config.stop=="pct" or config.only and owner!=config.only:
        return None,"4% от исполнения"
    if config.stop=="atr":
        return snap(x("close")-side*2*x("atr"),tick,side),"2 ATR от закрытия"
    reason = RULES[owner]
    if owner=="channel":
        sl = x("edge")-x("atr")/4
    elif owner=="average":
        anchors = c["snapshot"]["floors"]
        if anchors:
            sl = D(str(anchors[-1]))-x("atr")/2
        else:
            sl = x("close")-2*x("atr")
            reason = "Нет опоры · 2 ATR"
    elif owner=="pullback":
        sl = max(x("local"),D(str(c["short"])))+tick
    else:
        sl = x("local")-side*2*tick
    return snap(sl,tick,side),reason


def enrich(c,market,sector):
    x = c["x"]
    side = c["side"]
    base = score(x,c["owner"],{})["quality"]
    peers,rs = sector
    def bound(q):
        return max(-1.,min(1.,q))
    broad = 2*market["breadth"]-1 if market["n"]>=10 else 0
    # Дополнительные баллы не являются оценкой вероятности.
    peer = 12*bound(side*rs/.06) if peers>=2 else 0.
    adx = 8*bound((x["adx"]-20)/20)*bound(x["strength"]/.05)
    volume = 6*bound(x["relative"]-1)
    quality = 6*(1 if x["falsebreak"] or c["owner"]=="sweep" else bound(x["breakout"])) if (
        c["owner"] in ("pa_turn","sweep")) else 6*bound(x["breakout"])
    return dict(c,base=base,priority=base+peer+adx+volume+quality+10*side*broad,
        breadth=market["breadth"],universe=market["n"],peer_count=peers,peer_rs=rs,
        peer_points=peer,adx_points=adx,volume_points=volume,break_points=quality,broad_points=10*side*broad)


def allocation(c,dd,dynamic):
    """Число мест Long/Short, доля капитала на вход и риск. Старые позиции не закрываются."""
    if not dynamic:
        return "Статично",3,3,20.,.01
    x,b = c["x"],c["breadth"]
    if x["crisis"]:
        label,long,short,cap = "Стресс",1,1,10.
    elif c["universe"]>=10 and x["bull"] and b>=.6:
        label,long,short,cap = "Рост",3,1,20.
    elif c["universe"]>=10 and x["bear"] and b<=.4:
        label,long,short,cap = "Снижение",1,3,20.
    else:
        label,long,short,cap = "Переход",1,1,15.
    k = .25 if dd>=.15 else .5 if dd>=.08 else 1.
    return label,long,short,cap*k,.01*k


def budget(c,config,opening,nav,free,dd,*,protection=None,limits=None):
    """Уровни и размер по худшей цене в коридоре. Никакого будущего high/low."""
    side = c["side"]
    sl,reason = protection if protection is not None else level(c,config)
    tick,lot = D(str(c["tick"])),c["lot"]
    mode,long,short,cap,risk = limits if limits is not None else allocation(c,dd,config.dynamic)
    trigger = None
    if c["owner"]=="sweep":
        trigger = snap(D(str(c["threshold"]))+side*tick,tick,-side)
        opening = trigger
    ref = D(str(opening or 0))
    hi,lo = ref*D("1.01"),ref*D(".99")
    if trigger:
        # Дополнительный опыт H10 после активации. Нельзя исполнить за стопом.
        if c.get("both_prices") and sl is not None:
            if side>0:
                lo = max(lo,min(ref,D(str(sl))+tick))
            else:
                hi = min(hi,max(ref,D(str(sl))-tick))
        elif side>0:
            lo = ref
        else:
            hi = ref
    worst = hi*D(".04")+tick if sl is None else (hi-D(str(sl)) if side>0 else D(str(sl))-lo)
    capital = D(str(nav))
    limit = capital*D(str(risk))
    if config.split and c["owner"] in ("average","channel"):
        limit = (min(D(str(c["left"])),limit*D(".3")) if c.get("parent") else limit*D(".7"))
    why,n = "",0
    if not ref:
        why = "Нет открытия"
    elif sl is not None and (sl<=0 or (lo<=D(str(sl)) if side>0 else hi>=D(str(sl)))):
        why = "Неверная сторона SL"
    elif worst>ref/10:
        why = "Риск выше 10%"
    elif limit<=0:
        why = "Риск исчерпан"
    else:
        n = min(int(D(str(free))/(hi*D("1.004"))),int(capital*D(str(cap))/100/hi),
                int(limit/worst),int(c["previous"])//10)//lot*lot
        if n<=0:
            why,n = "Бюджет или лот",0
    return dict(n=n,sl=sl,rule=reason,trigger=trigger,lo=float(lo),hi=float(hi),why=why,
                mode=mode,cap=cap,long=long,short=short,unit=float(worst),risk=float(limit),
                idea=float(capital*D(str(risk))),reserve=float(n*hi*D("1.004")))
