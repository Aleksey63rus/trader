"""Два длинных участка разработки М5. Исполнение, ограничения и денежная арифметика М4."""
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal as D

from backtesting.m5_liquidity import limits
from backtesting.pilot import passive_entry, transitions
from backtesting.portfolio import Account, Bar, Dividend, Order, Scenario, Session, SessionEngine
from market_data.m5_terms import SCALE, conditions, freeze, settlement_days
from research.m5_seven_protocol import CAPITAL, PERIODS, POLICY, WINDOWS
from risk.sizing import ZERO, grid, money, totals

SECTOR = {"SBER":"BANK","GAZP":"ENERGY","ROSN":"ENERGY","LKOH":"ENERGY",
          "NVTK":"ENERGY","MGNT":"RETAIL","NLMK":"STEEL"}
CASH = D(CAPITAL)


def quote(symbol, row, tag, forecast):
    lot,tick = conditions(symbol, row["date"])
    pair = row["tape"]["openings"].get(tag)
    if not pair:
        return Bar(fresh=False,lot=lot,tick=tick)
    opening = D(pair[0])/SCALE
    # Снимок открытия. Высокая, низкая и последняя цены самой минуты ещё неизвестны.
    return Bar(issuer=symbol, sector=SECTOR[symbol], group=SECTOR[symbol], lot=lot, tick=tick,
               open=opening, high=opening, low=opening, close=opening, floor=tick, ceiling=D(10)**9,
               available=forecast or 0)


def models(rows):
    parts = defaultdict(list)
    for r in rows:
        if r["valid"]:
            parts[r["segment"]].append(r)
    result = {}
    for rule,params in WINDOWS.items():
        for mode,window in zip(("short","base","long"),params,strict=True):
            result[rule,mode] = {k:v for raw in parts.values() for k,v in transitions(raw,rule,window).items()}
    return result


class Dataset:
    def __init__(self, source, main, dividends):
        self.main = set(main)
        self.settled = settlement_days(main)
        self.rows, self.signals, self.quotes, self.days, self.late = {}, {}, {}, set(), {}
        self.cashflows = defaultdict(dict)
        self.depth = {}
        self.liquidity = []
        for s, rows in source.items():
            self.rows[s] = {r["date"]:r for r in rows if r["valid"]}
            self.days.update(self.rows[s])
            self.signals[s] = models(rows)
            extra = freeze(s,late=True)
            self.late[s], self.depth[s] = extra["lows"],extra["proof"]
            for tag in ("10:00","10:15"):
                for x in limits(rows,tag):
                    day = x["date"]
                    self.quotes[s,day,tag] = quote(s,self.rows[s][day],tag,x["low"])
                    if tag=="10:00":
                        self.liquidity.append(x)
        self.days = sorted(self.days)
        for i,item in enumerate(dividends):
            s, ex = item["symbol"],item["ex"]
            if any(lo <= ex <= hi for lo,hi in PERIODS.values()) and item["evidence"] not in ("issuer","two"):
                raise ValueError(f"Не подтверждена дата и сумма {s} {ex}")
            self.cashflows[ex][f"{s}_{i}"] = Dividend(symbol=s, per_share=D(item["amount"]))
        self.cache = {}

    def schedule(self, run):
        names = run.names
        tag = "10:15" if run.profile=="late" else "10:00"
        with_rights = run.profile!="price"
        key = (run.period,names,tag,with_rights)
        if key in self.cache:
            return self.cache[key]
        lo,hi = PERIODS[run.period]
        dates = [d for d in self.days if lo<=d<=hi and any(d in self.rows[s] for s in names)]
        before = max(d for d in self.days if d<lo and all(d in self.rows[s] for s in names))
        schedule = []
        for day in [before,*dates]:
            primary = day in self.main and day != before
            bars = {s:self.quotes[s,day,tag] for s in names} if primary else {}
            rights = {k:v for k,v in self.cashflows.get(day,{}).items() if v.symbol in names
                      and with_rights and day!=before}
            close = {s:D(str(self.rows[s][day]["close"])) for s in names if day in self.rows[s]}
            schedule.append((day,close,Session(opens=day+"T"+tag,closes=day+"T18:40",
                main=primary,bars=bars,dividends=rights,settles=self.settled.get(day,date.max.isoformat()))))
        self.cache[key] = schedule
        return schedule

    def state(self,run,s,day):
        variant = run.profile if run.profile in ("short","long") else "base"
        return self.signals[s][run.strategy,variant].get(day,"unknown")


def touch(lows, stop, until="18:40"):
    for tag,opening,low,volume in lows:
        if tag >= until:
            break
        if low <= stop*SCALE:
            return tag, min(stop,D(opening)/SCALE), volume
    return None


class MarketDay(SessionEngine):
    def log(self,kind,symbol,reason,**details):
        if kind=="right" and not details["amount"]:
            return
        plan = details.pop("plan",None)
        if plan:
            details.update(risk=plan.get("risk"),stop=plan.get("stop"))
        self.events.append(dict(kind=kind,symbol=symbol,time=self.moment,reason=reason,**details))

    def close_signal(self, s, state, price, tick):
        if state not in ("enter","exit") or any(o.action=="sell" for o in self.a.orders.get(s,())):
            return
        buy = state=="enter"
        ready = datetime.combine(self.day+timedelta(days=1),datetime.min.time())
        stop = grid(price*D(".96"),tick) if buy else None
        signal = Order(action="buy" if buy else "sell",source=f"{s}/{self.day}",
                       reason="Вход М3" if buy else "Выход М3",ready=ready,
                       eligible=ready+timedelta(minutes=self.policy.delay_minutes),priority=0,
                       expires=ready+timedelta(days=1) if buy else None,stop=stop)
        self.a.orders[s] = [signal]
        self.log("decision",s,signal.reason,source=signal.source,stop=stop)

    def prepare_open(self):
        for s,q in self.s.bars.items():
            if s in self.a.positions:
                p = self.a.positions[s]
                if p.shares % q.lot:
                    raise ValueError("Остаток не соответствует новому лоту")
                p.stop, p.lot, p.tick = grid(p.stop,q.tick), q.lot,q.tick
            for o in self.a.orders.get(s,()):
                if o.stop:
                    o.stop = grid(o.stop,q.tick)

    def protect(self, market, tag, end="18:40"):
        moves = []
        for s,p in sorted(self.a.positions.items()):
            if s in self.exiting or not self.s.bars[s].observed:
                continue
            day = self.day.isoformat()
            lows = market.late[s][day] if tag=="10:15" else market.rows[s][day]["tape"]["lows"]
            hit = touch(lows,p.stop,end)
            if hit:
                moves.append((hit[0],s,hit[1]))
        for moment,s,price in sorted(moves):
            self.moment = moment
            pos = self.a.positions[s]
            self.sell(s,price,"Разрыв через защиту" if price<pos.stop else "Защита",pos.source)

    def process(self, market, run, day, closes):
        self.moment = "00:00"
        self.balances()
        self.expire()
        if self.s.main:
            tag = self.s.opens.strftime("%H:%M")
            if tag=="10:15":
                saved = self.s
                early = {s:market.quotes[s,day,"10:00"].model_copy(update={"available":q.available})
                         for s,q in self.s.bars.items()}
                self.s = saved.model_copy(update={"bars":early, "opens":saved.opens.replace(minute=0)})
                self.prepare_open()
                self.protect(market,"10:00","10:15")
                self.s = saved
            self.moment = tag
            self.prepare_open()
            self.mark()
            self.opening()
            self.protect(market,tag)
        self.moment = "D"
        for s,p in self.a.positions.items():
            if s in closes:
                p.mark, p.marked, p.stale = closes[s],day,False
        for s,price in closes.items():
            self.close_signal(s,market.state(run,s,day),price,conditions(s,day)[1])
        a = self.a
        balance = totals(a,a.due(),self.policy)
        a.peak = max(a.peak,balance["equity"])
        if a.cash < 0 or balance["equity"] != CASH+a.realized+a.income+balance["unrealized"]:
            raise ArithmeticError("Баланс счёта М4 не сходится")
        return dict(day=day,equity=balance["equity"],cash=a.cash,due=a.due(),income=a.income,
                    fees=a.fees,friction=a.friction,realized=a.realized,unrealized=balance["unrealized"],
                    shares={s:p.shares for s,p in a.positions.items()},pending=sum(map(len,a.orders.values())),
                    events=self.events,paused=balance["paused"])


def passive(schedule, run):
    cash, income, fees, friction = CASH, ZERO, ZERO, ZERO
    qty, prices, curve = {}, {}, []
    first = run.strategy=="hold"
    for day,closes,session in schedule:
        events = []
        for key,d in session.dividends.items():
            amount = money(d.per_share*qty.get(d.symbol,0))
            if amount:
                income += amount
                events.append(dict(kind="right",symbol=d.symbol,time="00:00",reason="Право на дивиденд",
                                   reference=key,amount=amount))
        if session.main and first:
            first=False
            for s,q in sorted(session.bars.items()):
                fill = passive_entry(q,CASH/len(run.names),POLICY[run.profile]) if q.observed else None
                moment = session.opens.strftime("%H:%M")
                if not fill or not fill["quantity"]:
                    events.append(dict(kind="blocked",symbol=s,time=moment,reason="Нет открытия, лота или лимита"))
                    continue
                cash -= fill["amount"]
                fees += fill["fee"]
                friction += fill["friction"]
                qty[s] = fill["quantity"]
                events.append(dict(kind="buy",symbol=s,time=moment,reason="Удержание",**fill))
        prices.update(closes)
        equity = cash + income + sum((money(prices[s]*n) for s,n in qty.items()),ZERO)
        curve.append(dict(day=day,equity=equity,cash=cash,due=income,income=income,fees=fees,
                          friction=friction,realized=ZERO,unrealized=equity-CASH-income,
                          shares=qty.copy(),pending=0,events=events,paused=False))
    return curve


def simulate(market,run):
    schedule = market.schedule(run)
    if run.strategy in ("cash","hold"):
        return passive(schedule,run)
    account = Account(cash=CASH, peak=CASH)
    curve = []
    # Ограничение М4 на размер одной пачки сессий. Счёт и все заявки едины для всего отрезка.
    for start in range(0,len(schedule),366):
        part = schedule[start:start+366]
        case = Scenario(capital=CASH,policy=POLICY[run.profile],sessions=[item[2] for item in part])
        for day,closes,session in part:
            engine = MarketDay(case,account,session)
            curve.append(engine.process(market,run,day,closes))
    return curve
