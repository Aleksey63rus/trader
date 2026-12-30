"""Лабораторное воспроизведение неизменных входов. Денежные потоки проверяются отдельно."""
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from backtesting.targets import Targets, FIXED
from market_data.snapshots import digest, encode
from research import fractal_report, shorts
from research.m1 import save
from research.pa_moex_publish import trades
from research.target_study import HOME, FEES, file, prepare
from risk.shorts import Holding

MODELS = ("add","even","four","eight",*FIXED,"split","pieces","adaptive","mix")


def entries(days):
    return [(r["day"],e["time"],e["source"],e["side"],e["quantity"],D(e["price"]),D(e["fee"]),D(e["stop"]))
            for r in days for e in r["events"] if e["kind"]=="entry"]


class LockedEntries:
    """Берём уже исполненные входы контрольного журнала с их ценовым коридором и объёмом."""
    def __init__(self,v,tape,trial,control):
        super().__init__(v,tape,trial)
        self.orders=defaultdict(dict)
        self.lock={}
        for day in control:
            d=day["day"]
            plans={}
            for e in day["events"]:
                if e["kind"]=="order":
                    plans[e["source"]]=dict(e,qty=0)
                if e["kind"]!="entry":
                    continue
                src=e["source"]
                plan=plans[src]
                plan["qty"]+=e["quantity"]
                self.orders[d][e["symbol"]]=plan
                self.lock[src]=d+" "+e["time"]

    def plan(self,d,session,paused):
        self.pending.clear()
        jobs={}
        for s,e in self.orders.get(d,{}).items():
            if s in self.book:
                raise ValueError("Позиция не успела закрыться")
            q=session.bars[s]
            order={k:D(v) if k in ("low","high","nav","reserved","stop") else v for k,v in e.items()}
            p=Holding(s,e["side"],e["model"],e["source"],order["stop"],q.open,q.lot,q.tick,q.sector)
            jobs[s]=(p,order)
            self.events.append(order)
        return jobs

    def cross(self,d,p,bar):
        return d+" "+bar[0]>self.lock[p.source] and super().cross(d,p,bar)

    def scheduled(self,d,p):
        return [(t,x) for t,x in super().scheduled(d,p) if x.known>self.lock[p.source]]

    def decide(self,d,closes):
        super().decide(d,closes)
        self.pending.clear()


class Locked(LockedEntries, Targets):
    pass


def run(verify=False, *, prepare=prepare, account_type=Locked, models=MODELS, home=HOME):
    root,archive=fractal_report.read()
    v=prepare()
    out=[]
    with ExitStack() as stack:
        tape=Tape(stack)
        for fee in FEES:
            control=Test("all",fee,version="add")
            raw=json.loads(zlib.decompress(file(root,control).read_bytes()))
            if digest(raw)!=archive["results"][control.key]["proof"]:
                raise ValueError("Неверный контроль H3")
            fixed=entries(raw["days"])
            for rule in models:
                t=Test("all",fee,version=rule)
                account=account_type(v,tape,t,raw["days"])
                days=[account.tick(*a) for a in v.schedule(t)]
                if fixed!=entries(days) or any(r["margin_call"] for r in days):
                    raise ValueError("Изменился вход или потребовалась маржа "+t.key)
                shorts.verify(v,tape,t,days,entry_check=account.entry_check)
                values=trades(t.key,days,v.schedule(t)[-1][1])
                if any(x["remaining"] for x in values):
                    raise ValueError("Есть остатки")
                if rule=="add":
                    baseline={x["source"]:x for x in values}
                    if any(D(a["equity"])!=b["equity"] for a,b in zip(raw["days"],days,strict=True)):
                        raise ValueError("Изменился счёт контроля")
                    continue
                if {x["source"] for x in values}!=set(baseline):
                    raise ValueError("Разный набор позиций")
                for trade in values:
                    original=baseline[trade["source"]]
                    out.append(dict(tariff=fee,model=rule,source=trade["source"],symbol=trade["symbol"],
                        side=trade["side"],start=trade["entry"],qty=trade["qty"],old_end=original["last_fill"],
                        new_end=trade["last_fill"],reason=trade["reason"],base=original["pnl"],
                        new=trade["pnl"],delta=trade["pnl"]-original["pnl"]))
                print(t.key,len(values),flush=True)
    body=encode(plain(out))
    path=home/"locked.json"
    if not verify:
        save(path,body)
    if body!=path.read_bytes():
        raise ValueError("Повтор не совпал")
    print("OK",len(out),digest(plain(out)))


if __name__=="__main__":
    run("--verify" in sys.argv)
