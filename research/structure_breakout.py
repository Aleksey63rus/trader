"""H8. Ложный пробой на закрытой свече. Виртуальные независимые позиции."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date, timedelta
from decimal import Decimal as D
from statistics import fmean
import sys

from backtesting.continuity import Tape, slice_order
from market_data.m5_terms import conditions
from market_data.snapshots import ROOT, digest, encode
from research.exit_data import inputs, NAMES, PANEL_KEY
from research.m1 import save
from research.short_plan import source, SOURCE
from research.structure_bench import paydays
from risk.shorts import allowed, borrow, policy
from risk.sizing import grid
from trend_models.false_breakout import bars, pivots, scan, levels
from trend_models.fractal_stop import Pivot

HOME = ROOT/"data/research/structure_20261230"
FIRST, THROUGH = "2017-02-01", "2026-12-25"


def entry_window(days,signal,frame):
    i = bisect_right(days,signal)
    end = date.fromisoformat(signal)+timedelta(days=7)
    return [d for d in days[i:i+(1 if frame=="D" else 7)] if d<=end.isoformat()]


def enter(s,side,window,tape,trigger,stop,lot,tick):
    if stop<=0 or (trigger-stop)*side<=0:
        return dict(status="Защита")
    # Резервируем по худшему краю ±1% и ограничиваем фактическое участие
    # в момент исполнения 10% оборота в акциях.
    upper,lower = trigger*D("1.01"),trigger*D(".99")
    risk = max(upper-stop,stop-lower)
    qty = min(int(D(1000)/risk),int(D(20000)/upper))//lot*lot
    if qty<=0:
        return dict(status="Лот")
    armed = None
    for day in window:
        if conditions(s,day)!=(lot,tick):
            return dict(status="Смена условий")
        for row in tape.rows(s,day):
            tag,_,hi,lo,_ = row
            stamp = day+" "+tag
            if side<0 and not allowed(day,tag):
                return dict(status="Запрет шорта")
            broken = lo<=float(stop) if side==1 else hi>=float(stop)
            touched = hi>=float(trigger) if side==1 else lo<=float(trigger)
            if armed:
                # Заявка на следующей доступной минуте. Дальше цену не ищем.
                p = slice_order(row,qty,lot,tick,policy("investor",side>0),side>0,D("Infinity"))
                if (not p or not lower<=p["price"]<=upper or (p["price"]-stop)*side<=0):
                    return dict(status="Нет исполнения",hit=armed)
                return dict(status="Вход",hit=armed,entry=stamp,price=float(p["price"]),
                            qty=p["quantity"],entry_fee=float(p["fee"]))
            if broken:
                return dict(status="Неясный порядок" if touched else "Отмена")
            if touched:
                armed = stamp
        if armed:
            return dict(status="Конец сессии",hit=armed)
    return dict(status="Срок" if window else "Нет нового периода")


def follow(item,days,daily,points,pays,tape,trail,*,until_stop=False,intraday=False):
    """Проверка сигнала и исполнения на минутах. Уровень начинает действовать
    не ранее первой основной сессии после подтверждения второго правого бара.
    """
    symbol,side,n = item["symbol"],item["side"],item["qty"]
    entry = item["entry"]
    start = days.index(entry[:10])
    limit = 40 if item["frame"]=="D" else 200
    px,stop = D(str(item["price"])),D(str(item["sl"]))
    risk = side*(px-stop)*n
    left = n
    fee = D(str(item["entry_fee"]))
    value = carry = rights = D(0)
    pending = None
    touched = None
    fills,changes = [],[]
    for i,d in enumerate(days[start:],start):
        lot,tick = conditions(symbol,d)
        if i>start:
            before = days[i-1]
            if side<0:
                carry+=borrow(D(str(daily[before]["close"]))*left,D(14),before,d)
            rights+=side*left*pays.get(d,D(0))
            if not until_stop and i>=start+limit and pending is None:
                pending = "Горизонт"
            if pending is None and trail and not intraday:
                for p in points.get((d,side),()):
                    if p.center[:10]<=entry[:10]:
                        continue
                    proposed = grid(p.level,tick,up=side<0)-2*side*tick
                    if (proposed-stop)*side>0:
                        stop = proposed
                        changes.append(dict(id=item["id"],known=p.known,pivot=p.center[:10],
                                            level=float(stop),active=d))
        # Дневной диапазон лишь исключает ненужное чтение минут. Цена для
        # срабатывания и исполнения берётся исключительно из основной сессии.
        updates = iter(points.get((d,side),()) if intraday and trail and not pending else ())
        change = next(updates,None)
        if pending is None and not change and ((side==1 and daily[d]["low"]>float(stop)) or
                                (side==-1 and daily[d]["high"]<float(stop))):
            continue
        for row in tape.rows(symbol,d):
            stamp = d+" "+row[0]
            if stamp<entry:
                continue
            while change and not pending and change.known<=stamp:
                proposed = grid(change.level,tick,up=side<0)-2*side*tick
                if change.center>=entry and proposed>0 and (proposed-stop)*side>0:
                    stop = proposed
                    changes.append(dict(id=item["id"],known=change.known,pivot=change.center,
                                        level=float(stop),active=stamp))
                change = next(updates,None)
            if pending is not None:
                part = slice_order(row,left,lot,tick,policy("investor",side<0),side<0,D("Infinity"))
                if not part:
                    continue
                q = part["quantity"]
                left-=q
                fee+=part["fee"]
                value+=part["price"]*q
                fills.append([stamp,q,float(part["price"])])
                if not left:
                    net = side*(value-px*n)-fee-carry+rights
                    return dict(status="Закрыта",exit=stamp,exit_px=float(value/n),
                        reason=pending,touched=touched,last=float(stop),net=float(net),
                        fee=float(fee),borrow=float(carry),rights=float(rights),parts=len(fills),
                        r=round(float(net/risk),7),pct=round(float(100*net/px/n),7)),changes
            elif (row[3]<=float(stop) if side==1 else row[2]>=float(stop)):
                pending,touched = "SL",stamp
    return dict(status="Открыта",touched=touched,last=float(stop)),changes


def trade(symbol,frame,bar,ref,wave,chain,days,daily,tape,points,pays,
          *,manual=None,origin="fractal"):
    side = ref.side
    window = entry_window(days,bar.day,frame)
    lot,tick = conditions(symbol,window[0] if window else bar.day)
    trigger,stop = manual or levels(bar,side,tick)
    k = "/".join([symbol,frame,bar.day,str(side),origin])
    t = dict(id=k,symbol=symbol,frame=frame,day=bar.day,side=side,prior_day=ref.center[:10],
        prior=float(ref.level),high=float(bar.high),low=float(bar.low),close=float(bar.close),
        trigger=float(trigger),sl=float(stop),wave=wave,status=None,entry=None,price=None,
        qty=0,exit=None,exit_px=None,last=float(stop),reason=None,net=None,r=None,pct=None,
        hit=None,touched=None,fee=None,entry_fee=None,borrow=None,rights=None,parts=0,
        fixed_r=None,fixed_pct=None,fixed_exit=None,fixed_px=None,complete=False,
        points=[[q.center[:10],float(q.level)] for q in chain])
    t.update(enter(symbol,side,window,tape,trigger,stop,lot,tick))
    if t["entry"] is None:
        return t,[]
    t["complete"] = days.index(t["entry"][:10])+(40 if frame=="D" else 200)<len(days)
    out,events = follow(t,days,daily,points,pays,tape,True)
    control,_ = follow(t,days,daily,points,pays,tape,False)
    t.update(out,fixed_r=control.get("r"),fixed_pct=control.get("pct"),
             fixed_exit=control.get("exit"),fixed_px=control.get("exit_px"))
    # Парное сравнение меняет только первый SL. Количество и переносы те же.
    percent = grid(D(str(t["price"]))*(1-side*D(".04")),tick,up=side<0)
    alternative,_ = follow(dict(t,sl=float(percent)),days,daily,points,pays,tape,True)
    t.update(pct_sl=float(percent),pct_exit=alternative.get("exit"),pct_net=alternative.get("net"),
             pct_result=alternative.get("pct"),pct_reason=alternative.get("reason"))
    if t["complete"] and any(t[k] is None for k in ("r","fixed_r","pct_result")):
        raise ValueError("Нет полного исполнения "+k)
    return t,events


def summary(trades):
    def mean(rows,field):
        return round(fmean(q[field] for q in rows),7) if rows else None
    out = []
    for frame in "DW":
        for period in ("all","C","2022"):
            group = [q for q in trades if q["frame"]==frame and (period=="all" or
                     period=="C" and q["day"]>="2024-01-01" or period=="2022" and q["day"][:4]=="2022")]
            for side in (0,1,-1):
                for subset in ("all","wave","other"):
                    rows = [q for q in group if (not side or q["side"]==side) and
                            (subset=="all" or q["wave"]==(subset=="wave"))]
                    full = [q for q in rows if q["complete"]]
                    out.append(dict(frame=frame,period=period,side=side,subset=subset,signals=len(rows),
                        filled=sum(bool(q["entry"]) for q in rows),closed=sum(bool(q["exit"]) for q in rows),
                        paired=len(full),wins=sum(q["net"]>0 for q in full),mean_r=mean(full,"r"),
                        mean_pct=mean(full,"pct"),fixed_r=mean(full,"fixed_r"),fixed_pct=mean(full,"fixed_pct"),
                        start4=mean(full,"pct_result"),
                        own_better=sum(q["net"]>q["pct_net"] for q in full),
                        own_worse=sum(q["net"]<q["pct_net"] for q in full),
                        better=sum(q["r"]>q["fixed_r"] for q in full),
                        worse=sum(q["r"]<q["fixed_r"] for q in full)))
    return out


def add_stop_path(example,name,days,lookup,levels,pays,tape,case="manual",intraday=False):
    """Иллюстрация авторского сопровождения без временного выхода на примере GAZP."""
    manual = example[case]
    record,stops = follow(manual,days,lookup,levels,pays,tape,True,until_stop=True,intraday=intraday)
    peak = manual["price"]
    known = None
    for day in days[days.index(manual["entry"][:10]):]:
        if record["touched"] and day>record["touched"][:10]:
            break
        for tag,_,hi,_,_ in tape.rows("GAZP",day):
            stamp = day+" "+tag
            if stamp<=manual["entry"] or record["touched"] and stamp>=record["touched"]:
                continue
            if hi>peak:
                peak,known = hi,stamp
    example[name] = dict(record,stops=stops,high=peak,high_time=known)


def symbol_study(symbol,days,daily,tape,pays):
    trades,changes,example = [],[],{}
    for frame in "DW":
        periods = list(bars([r for d,r in daily.items() if frame=="W" or r["primary"]],frame,THROUGH))
        pts = pivots(periods,frame)
        events = defaultdict(list)
        for p in pts:
            j = bisect_left(days,p.known[:10])
            if j<len(days):
                events[days[j],p.side].append(p)

        def run(bar,ref,wave=False,chain=(),**kwargs):
            return trade(symbol,frame,bar,ref,wave,chain,days,daily,tape,events,pays,**kwargs)

        for bar,ref,wave,chain in scan(periods,pts):
            if bar.day<FIRST:
                continue
            t,chart = run(bar,ref,wave,chain)
            trades.append(t)
            changes.extend(chart)
            if symbol=="GAZP" and frame=="D" and bar.day=="2026-08-24" and ref.side==1:
                manual,history = run(bar,ref,manual=(D(84),D("81.36")),origin="manual")
                example.update(daily=t,manual=manual,stops=chart,manual_stops=history)
                if manual["entry"]:
                    add_stop_path(example,"daily_follow",days,lookup=daily,levels=events,pays=pays,tape=tape)
                    add_stop_path(example,"raw_daily",days,daily,events,pays,tape,"daily")
        if symbol=="GAZP" and frame=="W":
            bar = next(b for b in periods if b.start=="2026-08-24")
            prev = periods[periods.index(bar)-1]
            if not bar.low<prev.low<bar.close:
                raise ValueError("Иное недельное условие GAZP")
            ref = Pivot(1,168,prev.start+" 00:00",bar.start+" 00:00",prev.low,None,None)
            week,chart = run(bar,ref,origin="previous")
            example.update(weekly=week,weekly_stops=chart)
            if example.get("manual") and example["manual"]["entry"]:
                add_stop_path(example,"weekly_follow",days,lookup=daily,levels=events,pays=pays,tape=tape)
                add_stop_path(example,"raw_weekly",days,daily,events,pays,tape,"daily")
    return trades,changes,example


def hourly_stops(symbol,record,days,daily,trades,example,pays,tape):
    """Контроль H3. Один минутный вход и один риск для разных частот переноса."""
    from research.fractal_study import frames,close
    from trend_models.fractal_stop import organize
    if record["missing"]:
        raise ValueError("Разрыв часов "+symbol)
    changes = []
    for size,points,_,_ in frames(record["rows"],(4,8)):
        code = "h"+str(size)
        active = {k:[p for _,p in v] for k,v in organize(points,days,close).items()}
        for q in trades:
            if not q["entry"]:
                continue
            out,chart = follow(q,days,daily,active,pays,tape,True,intraday=True)
            if q["complete"] and out["status"]!="Закрыта":
                raise ValueError("Нет выхода по "+code)
            q.update({code+"_"+k:out.get(k) for k in ("exit","exit_px","reason","net","pct","r","last")})
            changes.extend(dict(frame=code,**r) for r in chart)
        if example:
            for prefix,case in (("manual","manual"),("raw","daily")):
                add_stop_path(example,prefix+"_"+code,days,daily,active,pays,tape,case,True)
    return changes


def build():
    from research import pa_hours,pa_intraday_check
    from research.fractal_study import HOURS
    series = inputs()
    src = source()
    original,days,events,_,_ = src
    hours = pa_hours.prepare(src)
    if hours["key"]!=HOURS:
        raise ValueError("Изменён архив 1Ч")
    pa_intraday_check.repair(hours,src)
    if series["dates"]!=days or days!=sorted(set(days)) or days[-1]!=THROUGH:
        raise ValueError("Не совпал календарь М5 и H1")
    rights = defaultdict(lambda:defaultdict(D))
    for (s,day),group in paydays(days,events).items():
        rights[s][day] = sum(D(q["amount"]) for q in group)
    trades,changes,audit,shorter = [],[],[],[]
    example = {}
    with ExitStack() as stack:
        tape = Tape(stack)
        for s in NAMES:
            seq = [r for r in original[s] if r["valid"] and r["date"]<=THROUGH]
            lookup = {r["date"]:r for r in seq}
            if ([r["date"] for r in seq if r["primary"]]!=days or
                    any(any(r[k]!=series["series"][s][d][i]
                            for i,k in enumerate(("open","high","low","close"))) for d,r in lookup.items())):
                raise ValueError("Изменился дневной ряд "+s)
            t,c,ex = symbol_study(s,days,lookup,tape,rights[s])
            shorter.extend(hourly_stops(s,hours["data"]["symbols"][s],days,lookup,t,ex,rights[s],tape))
            trades.extend(t)
            changes.extend(c)
            if ex:
                example = ex
                con = tape.dbs[s]
                raw = [list(r) for r in con.execute(
                    "SELECT ts,open,high,low,close,volume FROM candles WHERE timeframe='1M' AND ts>=? AND ts<? ORDER BY ts",
                    ("2026-08-24","2026-08-26"))]
                example["minutes"] = digest(raw)
                example["first"] = next(r for r in raw if r[0][:10]=="2026-08-25" and r[2]>=84)
                example["first_main"] = next(r for r in raw if r[0][:10]=="2026-08-25" and r[0][11:16]>="10:00" and r[2]>=84)
                example["low_minute"] = min((r for r in raw if r[0][:10]=="2026-08-24"),key=lambda r:r[3])
            audit.append(dict(symbol=s,days=len(tape.cache),
                              minutes=digest([[d,rows] for (_,d),rows in sorted(tape.cache.items())])))
            tape.cache.clear()
            print(s,len(t),len(c),len(trades),flush=True)
    if not example or len(trades)!=len(set(q["id"] for q in trades)):
        raise ValueError("Дубликат идентификатора или нет примера GAZP")
    return dict(version=3,panel=PANEL_KEY,source=SOURCE,through=THROUGH,admission=False,
                hours=HOURS,intraday=shorter,
                summary=summary(trades),trades=trades,stops=changes,example=example,audit=audit,
                statuses=dict(Counter(t["status"] for t in trades)))


if __name__=="__main__":
    report = build()
    if "--preview" not in sys.argv:
        HOME.mkdir(exist_ok=True,parents=True)
        path = HOME/"breakout_v3.json"
        if "--verify" not in sys.argv:
            save(path,encode(report))
        if path.read_bytes()!=encode(report):
            raise ValueError("Не совпал повтор H8")
    for q in report["summary"]:
        if q["side"]==0 and q["period"]=="all":
            print(q)
    print(report["example"]["daily_follow"],report["example"]["weekly_follow"])
    print(report["statuses"],digest(report))
