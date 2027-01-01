"""H13. Замена интервала исполнения с теми же очередью и бухгалтерией H9."""
from decimal import Decimal as D

from backtesting.adapt import MAIN, queue
from backtesting.rotation import Rotation
from backtesting.structure import account, execute, path
from trend_models.structure import snap


class Protection:
    """Завершённая сессия меняет SL со следующего открытия. Цена входа не покрывает расходы."""

    def __init__(self,c,minutes,method="base",full=False):
        self.c,self.minutes,self.method,self.full = c,minutes,method,full
        self.touch = ""
        self.expanded = []
        self.skipped = 0

    def tighten(self,stop,best):
        c = self.c
        if self.method not in ("cost","half") or best+1e-9<abs(c["px"]-c["sl"]):
            return stop
        extra = best/2 if self.method=="half" else 0
        level = snap(D(str(c["px"]))+c["side"]*D(str(extra)),c["tick"],c["side"])
        return level if (level-stop)*c["side"]>0 else stop

    def session(self,d,row,i,stop,pending,ratio,frame):
        bars = row["bars"]
        if not bars or self.minutes is None:
            return bars
        # Без заявки достаточно экстремумов, если даже наиболее строгий возможный
        # SL этого дня вне диапазона. Для дней с новым фракталом берём все минуты.
        c = self.c
        side = c["side"]
        update = frame and any(q[0]==side and q[2]>c["start"]+" "+c["tag"]
                               for q in row["events"][str(frame)])
        touch = any((bar[3 if side>0 else 2]*ratio-stop)*side<=1e-8 for bar in bars)
        due = c["owner"]=="pullback" and i>=3
        if self.full or not i or pending or touch or due or update:
            self.expanded.append(d)
            return self.minutes.get(c["symbol"],d)
        self.skipped += 1
        return bars


def replay(c,fee,market,minutes,turns,method="base",full=False):
    tracker = Protection(c,minutes,method,full)
    days = market.calendar[market.number[c["start"]]:market.number[c.get("through",c["end"])]+1]
    frame = 0 if method=="fixed" else c["follow"]
    result = path(c,days,market.tape[c["symbol"]],fee,frame,turns=turns,replay=tracker)
    touch = tracker.touch
    if (bool(touch)!=(result["reason"]=="SL") or touch>=result["fills"][0][0]
            or result["fills"][0][0]<=c["start"]+" "+c["tag"]):
        raise ValueError("Ошибка в порядке выхода "+c["id"])
    if minutes and any(x[0][:10] not in tracker.expanded for x in result["fills"]):
        raise ValueError("Исполнение вне подтверждённых минут")
    drag = c["side"]*(result["last"]-result["price"])*c["quantity"] if touch else None
    result.update(touch=touch,drag=round(drag,5) if touch else None,
                  expanded=len(tracker.expanded),skipped=tracker.skipped)
    return result


def first_print(rows,hour):
    first = next((t[0] for t in rows if t[0][:2]==hour[:2]),None)
    if not first or first<hour:
        raise ValueError("Нет минуты внутри часа "+hour)
    return first


class Tape(Rotation):
    def __init__(self,market,minutes,signals=(),flip=False,method="base",resolution="mm",cache=None,
                 full=False,window=1):
        super().__init__(market,signals,flip)
        if resolution not in ("hh","mh","hm","mm"):
            raise ValueError("Интервал исполнения")
        self.minutes = minutes
        self.resolution = resolution
        self.window = window
        if window not in (1,5,15) or window>1 and resolution!="mm":
            raise ValueError("Окно минутного входа")
        self.method = method
        self.full = full
        self.cache = {} if cache is None else cache
        self.filled = {}
        self.sent = []

    def entry(self,c):
        if self.resolution[0]=="m":
            bars = self.minutes.get(c["symbol"],c["start"])
        else:
            bars = self.tape[c["symbol"]][c["start"]]["bars"]
        # Условные заявки попадают в очередь только к 10:00 по Москве.
        return [r for r in bars if r[0]>="10:00"] if c["owner"]=="sweep" else bars

    def attempt(self,c,b,bars,fee,instant):
        if self.window==1 or b["trigger"] is not None:
            return execute(c,b,bars,fee,instant)
        result = None,"Нет минуты в окне",""
        for bar in bars:
            if not "11:00"<=bar[0]<f"11:{self.window:02}":
                continue
            result = execute(c,b,[bar],fee,at=bar[0])
            if result[0]:
                return result
            if b["sl"] is not None and c["side"]*(bar[3 if c["side"]>0 else 2]-b["sl"])<=0:
                return None,"Защита нарушена при ожидании",bar[0]
        return result

    def simulate(self,c,fee,frame):
        if self.resolution=="hm":
            # Диагностика с ценой и объёмом часа. Час мог начать торговаться позже 11:00.
            rows = self.minutes.get(c["symbol"],c["start"])
            c["tag"] = first_print(rows,c["tag"])
        turns = self.turns[c["symbol"]]
        key = (c["id"],c["start"],c["tag"],c["px"],c["sl"],c["quantity"],c["fee"],frame,
               fee,self.method,self.resolution[1],self.full,
               tuple(sorted((day,sign) for day,sign in turns.items() if c["start"]<=day<=c["end"])))
        if key not in self.cache:
            source = self.minutes if self.resolution[1]=="m" else None
            self.cache[key] = replay(c,fee,self,source,turns,self.method,self.full)
        result = self.cache[key]
        self.filled[c["id"]] = c,result
        return result

    def run(self,cases,dates,fee,residual=False):
        def select(*args):
            batch = queue(*args,residual=residual)
            self.sent.extend((c,b) for c,b,_ in batch if b["n"])
            return batch
        a = account(self,cases,dates,MAIN,fee,True,planner=select,after_close=self.after_close,
                    entry_bars=self.entry,executor=self.attempt)
        self.reconcile(a)
        orders = {q["id"]:q for q in a["decisions"]}
        for t in a["trades"]:
            uid = t["id"]
            c,out = self.filled[uid]
            order = orders[uid]
            loss = max(0.,-t["net"])
            move = (t["exit_price"]-t["price"])*t["side"]
            t.update(budget=order["budget"],touch=out["touch"],drag=out["drag"],
                     first_fill=out["fills"][0][0],parts=len(out["fills"]),
                     over_risk=round(max(0.,loss-t["risk"]),5),
                     over_budget=round(max(0.,loss-order["budget"]),5),
                     gross=round(t["qty"]*move,5),taken=round(move,8),
                     share=round(move/t["mfe"]*100,4) if t["mfe"] else None,
                     skipped=out["skipped"],expanded=out["expanded"])
            if c["side"]!=t["side"] or t["touch"] and t["touch"]<t["entry"]:
                raise ValueError("Другая сторона или дата SL")
        return a
