"""H9. План защиты из среза сигнала и завершённой до отсечки истории."""
from decimal import Decimal as D
from math import isfinite
import numpy as np

from trend_models.adaptive_exit import AdaptiveExitEngine,utility
from trend_models.structure import Config,level,snap

STOPS = {"own":"Индивидуальный H8","pad":"Запас 0,25 ATR","zone":"Вторая опора","pct":"Контроль 4%"}
FRAMES = {0:"Без переноса",4:"4Ч",8:"8Ч",24:"1Д",168:"1Н"}
GRID = [(k,f) for k in ("own","pad","zone") for f in FRAMES]
LABELS = [k+"/"+str(f) for k,f in GRID]+["pct/0"]
FEATURES = ("atrp","hv","ratio","squeeze","adx","trend","strength","slope","rs","gaps",
            "relative","market20","marketvol","breadth","width","distance","depth")


def period(x):
    if x["crisis"] or x["atrp"]>=.04:
        return 4,"Стресс или ATR от 4%"
    if x["trend"]>0 and x["adx"]>=25 and x["strength"]>=.05:
        return 168,"Сильный попутный тренд"
    if x["adx"]<20 or x["trend"]<0:
        return 8,"Слабый ADX или встречная структура"
    return 24,"Умеренное движение"


def protect(c,method):
    if method=="pct":
        return level(c,Config(stop="pct"))
    sl,rule = level(c,Config())
    if method=="own":
        return sl,rule
    tick,atr,side = D(str(c["tick"])),D(str(c["levels"]["atr"])),c["side"]
    if method=="pad":
        raw,rule = D(str(sl))-side*atr/4,rule+" и ещё 0,25 ATR"
    elif method=="zone":
        name = c["owner"]
        if name=="channel":
            support = c["snapshot"]["floors"]
            if not support:
                return sl,"Нет опоры · "+rule
            raw,rule = D(str(support[-1]))-atr/4,"Опора 1Д − 0,25 ATR"
        elif name=="average":
            raw,rule = D(str(c["levels"]["edge"]))-atr/4,"Минимум 5 дней − 0,25 ATR"
        else:
            extreme = D(str(c["levels"]["local"]))
            if name=="pullback":
                extreme = max(extreme,D(str(c["short"])))
            raw,rule = extreme-side*atr/2,"За экстремумом на 0,5 ATR"
    else:
        raise ValueError(method)
    return snap(raw,tick,side),rule


def describe(c,bar):
    """Без данных часа исполнения, конечной даты и исходов."""
    x = dict(c["x"])
    l,s = c["levels"],c["side"]
    x.update(breadth=s*(c["breadth"]-.5),width=(bar["high"]-bar["low"])/l["atr"],
        distance=s*(l["close"]-protect(c,"own")[0])/l["atr"],
        depth=s*(c["ref"]-l["local"])/l["atr"] if c["owner"]=="sweep" else 0.)
    if not all(isfinite(x[k]) for k in FEATURES):
        raise ValueError("Неполный срез "+c["id"])
    return x


def select(u,choices,base):
    """Сравнение с одним и тем же базовым решением на соседних датах."""
    best = max(choices,key=lambda j:float(u[:,j].mean()))
    delta = u[:,best]-u[:,base]
    diff = float(delta.mean()-delta.std(ddof=1)/len(delta)**.5)
    return (best if diff>.05 else base),round(diff,6)


class AdaptiveProtection(AdaptiveExitEngine):
    """Нормировка, расстояние и функция потерь H5-A, отдельная сетка решений H9."""
    def __init__(self,history,cut):
        self.features = FEATURES
        self.k = 40
        self.cut = cut
        self.rows = sorted(history,key=lambda t:(t["day"],t["id"]))
        if not self.rows or any(t["end"]>=cut or t["day"]>=t["end"] for t in self.rows):
            raise ValueError("Будущая метка или незавершённый горизонт")
        self.last = max(t["end"] for t in self.rows)
        x = np.array([self.vector(t["x"]) for t in self.rows],float)
        r = np.array([t["r"] for t in self.rows],float)
        if (not np.isfinite(x).all() or not np.isfinite(r).all() or r.shape!=(len(x),len(GRID))
                or len({(t["owner"],t["side"]) for t in self.rows})!=1):
            raise ValueError("Несогласованное обучение")
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0),.05)
        self.x = np.clip((x-self.mean)/self.scale,-4,4)
        self.u = utility(r)

    def choose(self,day,x):
        if day<self.cut:
            raise ValueError("Модель из будущего")
        seen,ix = set(),[]
        for i in self.ranked(day,x):
            date = self.rows[i]["day"]
            if date not in seen:
                seen.add(date)
                ix.append(i)
                if len(ix)==self.k:
                    break
        result = fallback(x)
        result.update(cut=self.cut,last=self.last,n=len(ix),pool=len(self.rows))
        if len(ix)<25:
            return result
        u = self.u[ix]
        base = list(FRAMES).index(result["rule"])
        count = len(FRAMES)
        start,ds = select(u,range(0,len(GRID),count),0)
        follow,df = select(u,range(start,start+count),start+base)
        alone,dt = select(u,range(count),base)
        result.update(stop=GRID[start][0],frame=GRID[follow][1],timing=GRID[alone][1],
                      stop_margin=ds,frame_margin=df,timing_margin=dt,
                      nearest=[self.rows[i]["id"] for i in ix[:3]])
        return result

    def propose(self,c,bar,opening,capital,free,drawdown=0):
        """Автономный расчёт до заявки. Ни цен исполнения, ни последующих свечей не требуется."""
        from trend_models.structure import budget
        if (c["owner"],c["side"])!=(self.rows[0]["owner"],self.rows[0]["side"]):
            raise ValueError("Модель другой стратегии или стороны")
        choice = self.choose(c["day"],describe(c,bar))
        order = budget(c,Config(),opening,capital,free,drawdown,protection=protect(c,choice["stop"]))
        return dict(id=c["id"],choice=choice,order=order,research_only=True)


def fallback(x):
    f,reason = period(x)
    return dict(rule=f,reason=reason,frame=f,timing=f,stop="own",cut="",last="",n=0,pool=0,
                stop_margin=0.,frame_margin=0.,timing_margin=0.,nearest=[])


def predict(items,train):
    """На начало года отбрасываем весь незавершённый горизонт, включая уже выбитые позиции."""
    cache = {}
    def choose(c,year):
        if year<2021:
            return fallback(c["features"])
        owner,side = c["owner"],c["side"]
        cut = str(year)+"-01-01"
        key = owner,side,cut
        if key not in cache:
            rows = [q for q in train if q["owner"]==owner and q["side"]==side and q["end"]<cut]
            cache[key] = AdaptiveProtection(rows,cut) if rows else None
        model = cache[key]
        return model.choose(c["day"],c["features"]) if model else fallback(c["features"])
    out = {}
    for c in items:
        year = int(c["day"][:4])
        fixed = choose(c,min(year,2024))
        out[c["id"]] = dict(fixed=fixed,rolling=choose(c,year) if year>2024 else fixed)
    return out
