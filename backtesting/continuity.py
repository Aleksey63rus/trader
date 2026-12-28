"""Непрерывная реконструкция, пауза 2022 года и исполнения по наблюдаемым минутам."""
from collections import Counter, deque
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal as D
from statistics import median
from types import SimpleNamespace

from backtesting.m5_seven import CASH, quote, touch
from backtesting.multi import Market, simulate as original
from backtesting.portfolio import Account, Position, Receivable, Session
from market_data.continuity import settlements
from market_data.m5_depth import Archive, PREVIOUS, extract
from market_data.m5_terms import conditions
from market_data.moex_hours import hours
from market_data.snapshots import ROOT, readonly
from research.continuous_plan import DATES, NAMES
from research.m5_seven_protocol import POLICY
from research.m678_plan import MODELS
from risk.recovery import Recovery
from risk.sizing import ZERO, charge, exposure, grid, money, price_for, size, totals
from risk.targets import FAMILY


def continuous(rows):
    """Общий перерыв не является дефектом котировок эмитента."""
    turnover = deque(maxlen=20)
    for r in rows:
        if "2022-02-25"<r["date"]<"2022-03-24" and r["valid"]:
            raise ValueError("Цена во время остановки")
        if r["reset"] and not "2022-02-25"<r["date"]<="2022-03-24":
            raise ValueError("Необъяснённый разрыв")
        r["segment"] = 0
        r["previous_median"] = median(turnover) if len(turnover)==20 else None
        if r["primary"] and r["turnover"]:
            turnover.append(r["turnover"])
        if r["primary"] and "2022-03-24"<=r["date"]<="2022-03-30":
            r["tape"]["lows"] = [l for l in r["tape"]["lows"] if l[0]<"13:40"]


class History(Market):
    periods = DATES

    def __init__(self,inputs):
        src,main,payments,extra,key=inputs
        for rows in src.values():
            continuous(rows)
        # Дополнительное подтверждение суммы сохраняет проверку даты двумя календарями.
        checked=[dict(x,evidence="two") if x["evidence"]=="amount" else x for x in payments]
        super().__init__((src,main,checked,extra,key))
        self.settled=settlements(main)
        for s in NAMES:
            past=deque(maxlen=20)
            for d in main:
                r=self.rows[s][d]
                if "2022-03-24"<=d<="2022-04-30":
                    self.quotes[s,d,"10:00"]=quote(s,r,"10:00",sorted(past)[1])
                past.append(r["tape"]["openings"].get("10:00",(None,0))[1])

    def schedule(self,t):
        if t.period in self.schedules:
            return self.schedules[t.period]
        lo,hi=self.periods[t.period]
        before=max(d for d in self.days if d<lo and all(d in self.rows[s] for s in NAMES))
        result=[]
        for d in [before,*[x for x in self.days if lo<=x<=hi]]:
            primary=d in self.main and d!=before
            bars={s:self.quotes[s,d,"10:00"] for s in NAMES} if primary else {}
            prices={s:D(str(self.rows[s][d]["close"])) for s in NAMES if d in self.rows[s]}
            sess=Session(opens=d+"T10:00",closes=d+"T"+(hours(d,primary=True).end if primary else "18:40"),
                         main=primary,bars=bars,dividends=self.cashflows.get(d,{}) if d!=before else {},
                         settles=self.settled.get(d,date.max.isoformat()))
            result.append((d,prices,sess))
        self.schedules[t.period]=result
        return result


class Tape:
    def __init__(self,stack):
        self.dbs = {s:stack.enter_context(closing(readonly(ROOT/"data/markets"/(s+".sqlite")))) for s in NAMES}
        self.special={}
        self.cache={}
        for s in NAMES:
            raw=extract(Archive(PREVIOUS/"iss",offline=True),s)
            self.special[s]={**raw["check"],**raw["tail"]}

    def rows(self,s,d):
        if (s,d) in self.cache:
            return self.cache[s,d]
        h=hours(d,primary=True)
        if not h:
            raise ValueError("Торги остановлены")
        if d=="2026-11-06" or d>="2026-12-22":
            data=[(ts,x["open"],x["high"],x["low"],x["volume"]) for ts,x in sorted(self.special[s].items())
                  if ts[:10]==d and h.contains(ts[11:16])]
        else:
            data=self.dbs[s].execute("""SELECT ts,open,high,low,volume FROM candles
                WHERE timeframe='1M' AND ts>=? AND ts<? ORDER BY ts""",
                (d+" "+h.start+":00",d+" "+h.end+":00")).fetchall()
        result=[]
        for ts,o,hi,lo,vol in data:
            if not (ts[:10]==d and 0<lo<=o<=hi and int(vol)==vol and vol>0 and
                    (not result or ts[11:16]>result[-1][0])):
                raise ValueError("Повреждённая минута")
            result.append((ts[11:16],o,hi,lo,int(vol)))
        self.cache[s,d]=result
        return result


def slice_order(bar,remaining,lot,tick,policy,buy,limit=None):
    """Параметры поручения заданы до минуты. Исполнение учитывается после её завершения."""
    stamp,op,hi,lo,vol=bar
    px=price_for(D(str(op)),tick,policy,buy=buy)
    qty=min(remaining,int(vol*policy.participation_pct/100))//lot*lot
    if not qty or not D(str(lo))<=px<=D(str(hi)) or (buy and px>limit):
        return None
    fee=charge(px,lot,policy)*(qty//lot)
    value=money(px*qty)+(fee if buy else -fee)
    return dict(kind="buy" if buy else "sell",time=stamp,price=px,quantity=qty,amount=value,fee=fee,
                volume=vol,remaining=remaining-qty,friction=money(abs(px-D(str(op)))*qty))


def credit(account,reference,amount,when,as_of,document):
    """Принимается подтверждённая валовая выплата с реквизитами. Повтор запрещён."""
    if not document or not document.strip() or when>as_of or amount<=0 or account.rights.get(reference)!=amount:
        raise ValueError("Нет подтверждения выплаты")
    account.cash+=account.rights.pop(reference)
    account.paid.append(reference)


def legacy(t):
    return SimpleNamespace(model="mix" if t.model=="context" else t.model,mode=t.mode,period=t.period,key=t.key)


class Replay:
    def __init__(self,market,tape,t,*,receipts=(),models=None):
        self.market,self.tape,self.t=market,tape,t
        self.book=Account(cash=CASH,peak=CASH)
        self.policy=POLICY[t.variant if t.variant in ("strict","cost") else "base"]
        wait=None if t.variant=="volume" else 60 if t.variant=="wait60" else 20
        self.guard=Recovery(wait,CASH)
        self.models=MODELS[legacy(t).model] if models is None else models
        self.passive=t.model=="hold"
        self.first=True
        self.pending={}
        self.contribution=Counter()
        self.owners={}
        self.receipts=deque(sorted(receipts,key=lambda item:item["when"]))
        self.fresh_after=None

    def balance(self):
        return totals(self.book,self.book.due(),self.policy)

    def account_open(self,d,sess):
        a=self.book
        for sale in a.sales.copy():
            if sale.settle.isoformat()<=d:
                a.cash+=sale.amount
                a.sales.remove(sale)
        if self.t.variant!="price":
            for ref,x in sess.dividends.items():
                p=a.positions.get(x.symbol)
                if p:
                    value=money(p.shares*x.per_share)
                    a.income+=value
                    a.rights[ref]=value
                    self.contribution[self.owners[x.symbol]]+=value
                    self.log.append(dict(kind="right",reference=ref,symbol=x.symbol,amount=value,time="00:00"))
        # Факт выплаты, известный до открытия. Проверка идёт по отдельному праву,
        # включая две выплаты одного эмитента на одну дату. В историческом прогоне документов нет.
        cutoff=datetime.fromisoformat(d+("T10:00" if sess.main else "T00:00"))
        while self.receipts and self.receipts[0]["when"]<cutoff:
            proof=self.receipts[0]
            ref=proof["reference"]
            if ref in sess.dividends and proof["when"].date()<date.fromisoformat(d):
                raise ValueError("Получение до возникновения права")
            credit(a,as_of=cutoff,**proof)
            self.log.append(dict(kind="credit",symbol=ref.split("_")[0],reference=ref,
                                 amount=proof["amount"],time=cutoff.strftime("%H:%M")))
            self.receipts.popleft()
        if sess.main:
            for s,p in a.positions.items():
                q=sess.bars[s]
                p.stop=grid(p.stop,q.tick)
                p.lot,p.tick=q.lot,q.tick
                p.stale=not q.observed
                if q.observed:
                    p.mark=q.open

    def decisions(self,d,closes):
        if self.passive:
            return
        for s,cl in closes.items():
            states=self.market.state(legacy(self.t),s,d)
            entries=sorted(k for k,x in states.items() if x=="enter")
            exits=[k for k,x in states.items() if x=="exit"]
            if s in self.book.positions:
                if self.owners[s] in exits:
                    self.pending.setdefault(s,("sell","Сигнал",d,None))
            elif entries:
                if exits:
                    self.log.append(dict(kind="blocked",symbol=s,reason="Конфликт",time="D"))
                else:
                    self.pending[s]=("buy",entries[0],d,grid(cl*D(".96"),conditions(s,d)[1]))

    def plan(self,d,s,item,q):
        _,owner,issue,stop=item
        a=self.book
        if not q.observed or self.guard.factor==0 and not self.passive:
            return 0,None,"Нет открытия" if not q.observed else "Пауза"
        # Резервируем по предельной цене, не увеличиваем объём после наблюдения минуты.
        ceiling=grid(q.open*D("1.005"),q.tick)
        px=price_for(ceiling,q.tick,self.policy,buy=True)
        cost=money(px*q.lot)+charge(px,q.lot,self.policy)
        if self.passive:
            return int((CASH/len(NAMES))//cost)*q.lot,px,"Удержание"
        if q.open<=stop:
            return 0,None,"Открытие ниже защиты"
        if self.fresh_after and issue<self.fresh_after:
            return 0,None,"Сигнал до перезапуска"
        equity=self.balance()["equity"]
        left=equity*D(".03")/len(self.models)-sum(
            exposure(p,self.policy) for k,p in a.positions.items() if FAMILY[self.owners[k]]==FAMILY[owner])
        factor=self.guard.factor
        if self.t.model=="context" and self.market.f.context[issue]["reduce"]:
            factor/=2
        risk=max(ZERO,min(left,equity*D(".01")*factor))
        pol=self.policy.model_copy(update={"budget":risk,"drawdown_pct":D(100)})
        bar=q.model_copy(update={"open":ceiling})
        order=SimpleNamespace(stop=grid(stop,q.tick),target=None,close_below=None)
        proposed=size(a,a.due(),pol,s,bar,order)
        room=max(ZERO,self.budget-self.spent)
        lots=min(proposed["lots"],int(room//cost))
        return lots*q.lot,px,proposed["reason"] if proposed["lots"]==0 else "Оборот"

    def reserve(self,d,sess):
        a=self.book
        if self.passive and self.first:
            self.pending={s:("buy","hold",d,None) for s in NAMES}
            self.first=False
        items={s:order for s,order in self.pending.items() if order[0]=="buy"}
        if not items:
            return {}
        reserved={}
        self.book=a.model_copy(deep=True)
        owners=self.owners
        self.owners=owners.copy()
        self.budget=self.balance()["equity"]*D(".30")
        self.spent=ZERO
        for s,item in sorted(items.items()):
            _,model,issued,stop=item
            del self.pending[s]
            q=sess.bars[s]
            qty,px,why=self.plan(d,s,item,q)
            if not qty:
                self.log.append(dict(kind="blocked",symbol=s,reason=why,time="10:00"))
                continue
            cost=money(px*qty)+charge(px,q.lot,self.policy)*(qty//q.lot)
            floor=grid(stop,q.tick) if stop else q.tick
            self.book.positions[s]=Position(issuer=q.issuer,sector=q.sector,group=q.group,tick=q.tick,
                lot=q.lot,shares=qty,cost=cost,mark=q.open,marked=d,stop=floor,source=s+"/"+issued)
            self.book.cash-=cost
            self.owners[s]=model
            self.spent+=cost
            reserved[s]=(qty,px,self.book.positions[s])
            self.log.append(dict(kind="order",symbol=s,time="10:00",model=model,source=issued,
                                 quantity=qty,limit=px,stop=floor))
        self.book,self.owners=a,owners
        return reserved

    def fill(self,d,s,part,why):
        a=self.book
        p=a.positions[s]
        model=self.owners[s]
        qty,amount=part["quantity"],part["amount"]
        if part["kind"]=="buy":
            p.shares+=qty
            p.cost+=amount
            a.cash-=amount
            self.contribution[model]-=amount
        else:
            basis=money(p.cost*qty/p.shares)
            p.cost-=basis
            p.shares-=qty
            part["pnl"]=amount-basis
            a.realized+=part["pnl"]
            a.sales.append(Receivable(symbol=s,amount=amount,settle=self.market.settled[d]))
            self.contribution[model]+=amount
            if not p.shares:
                del a.positions[s],self.owners[s]
                self.pending.pop(s,None)
        a.friction+=part["friction"]
        a.fees+=part["fee"]
        self.log.append(dict(**part,symbol=s,reason=why,model=model,source=p.source))

    def execute(self,d,s,request):
        a=self.book
        held=a.positions.get(s)
        if not request and self.passive:
            return
        selling=self.pending.get(s)
        trigger=None
        if held and not self.passive:
            lows=self.market.lows(s,d,True)+self.market.lows(s,d)
            hit=touch(lows,held.stop,"18:55")
            trigger=hit[0] if hit else None
            if not selling and not trigger:
                return
        bars=self.tape.rows(s,d)
        remaining,limit,template=request or (0,None,None)
        bought=False
        # На момент t известна только ранее сформированная заявка.
        # Объём и диапазон t фиксируют её исполнение к окончанию минуты.
        for bar in bars:
            stamp=bar[0]
            p=a.positions.get(s)
            if p and (selling and stamp>=("00:00" if selling[1]=="Защита" else "10:00")
                      or trigger and stamp>trigger):
                if trigger and stamp>trigger:
                    selling=("sell","Защита",d,None)
                part=slice_order(bar,p.shares,p.lot,p.tick,self.policy,False)
                if part:
                    self.fill(d,s,part,selling[1])
                    if s not in a.positions:
                        break
                continue
            if not request or stamp<"10:01":
                continue
            if remaining and stamp<="10:15":
                if not self.passive and D(str(bar[1]))<=template.stop:
                    remaining=0
                    self.log.append(dict(kind="cancel",symbol=s,time=stamp,reason="Ниже защиты"))
                else:
                    part=slice_order(bar,remaining,template.lot,template.tick,self.policy,True,limit)
                    if part:
                        if not bought:
                            a.positions[s]=template.model_copy(update={"shares":0,"cost":ZERO})
                            self.owners[s]=next(e["model"] for e in self.log if e["kind"]=="order" and e["symbol"]==s)
                            bought=True
                        self.fill(d,s,part,"Покупка")
                        remaining=part["remaining"]
            p=a.positions.get(s)
            if p and not self.passive and D(str(bar[3]))<=p.stop:
                trigger=stamp
                if remaining:
                    self.log.append(dict(kind="cancel",symbol=s,time=stamp,reason="Касание защиты",quantity=remaining))
                remaining=0
            if stamp>"10:15" and not p:
                break
            if self.passive and (not remaining or stamp>"10:15"):
                break
        if trigger and s in a.positions:
            self.pending[s]=("sell","Защита",d,None)
        if remaining:
            self.log.append(dict(kind="cancel",symbol=s,time="10:16",reason="Лимит времени",quantity=remaining))
        if s in a.positions and s in self.pending:
            self.log.append(dict(kind="carry",symbol=s,time="D",quantity=a.positions[s].shares,
                                 reason=self.pending[s][1]))

    def step(self,d,prices,sess):
        a=self.book
        self.log=[]
        self.account_open(d,sess)
        for s,item in list(self.pending.items()):
            if item[0]=="buy" and (date.fromisoformat(d)-date.fromisoformat(item[2])).days>1:
                self.log.append(dict(kind="expired",symbol=s,time="00:00",source=item[2]))
                del self.pending[s]
        if sess.main:
            self.guard.observe(self.balance()["equity"],not a.positions)
            requests=self.reserve(d,sess)
            for s in sorted(set(a.positions)|set(requests)):
                self.execute(d,s,requests.get(s))
        for s,p in a.positions.items():
            if s in prices:
                p.mark,p.marked,p.stale=prices[s],d,False
        status=self.guard.status
        equity=self.balance()["equity"]
        self.guard.observe(equity,not a.positions,count=sess.main)
        if status=="pause" and self.guard.status=="reduced":
            self.fresh_after=d
            self.log.append(dict(kind="resume",time="D",symbol="*",equity=equity))
        self.decisions(d,prices)
        a.peak=max(a.peak,equity)
        contrib=self.contribution.copy()
        for s,p in a.positions.items():
            contrib[self.owners[s]]+=money(p.shares*p.mark)
        if (a.cash<0 or CASH+sum(contrib.values())!=equity or
                CASH+a.realized+a.income+self.balance()["unrealized"]!=equity):
            raise ArithmeticError("Расхождение денежных остатков "+d)
        self.log.sort(key=lambda e:e["time"])
        return dict(day=d,equity=equity,fees=a.fees,friction=a.friction,cash=a.cash,due=a.due(),
                    income=a.income,shares={s:p.shares for s,p in a.positions.items()},pending=len(self.pending),
                    realized=a.realized,unrealized=self.balance()["unrealized"],events=self.log,
                    paused=self.guard.factor==0,status=self.guard.status,
                    attribution=dict(contrib),peak=a.peak)


def simulate(market,tape,t):
    if t.variant=="legacy":
        return original(market,legacy(t))
    engine=Replay(market,tape,t)
    return [engine.step(*part) for part in market.schedule(t)],{}
