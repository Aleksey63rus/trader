"""Счёт VCP на исторических составах IMOEX. Оценочные параметры не заменяют М5."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
from types import SimpleNamespace
import zlib

from backtesting.continuity import Tape
from backtesting.pa_moex import Portfolio,Test
from backtesting.pilot_metrics import plain
from market_data.continuity import settlements
from market_data.m5_iss import Archive
from market_data.m5_terms import conditions
from market_data.moex_hours import hours
from market_data.snapshots import digest,encode
from research import exit_rights, shorts
from research.exit_data import (HOME, NAMES, full, minute, infer, compatible, candidates,
                                 inputs, overnight, PANEL_KEY)
from research.exit_scale import original,scale
from research.exit_study import PROTOCOL, DOC, FEES
from research.m1 import save
from research.short_plan import source

SECTORS={
    "finance":"SBER SBERP MOEX SVCB VTBR CBOM T TCSG DOMRF",
    "energy":"LKOH GAZP ROSN NVTK BANE SNGS SNGSP TATN TATNP TRNFP",
    "metal":"GMKN NLMK CHMF MAGN ALRS RUAL POLY POGR PLZL ENPG",
    "consumer":"FIVE X5 AGRO FIXP DSKY MGNT",
    "utility":"HYDR IRAO FEES", "telecom":"MFON RTKM MTSS",
    "tech":"HHRU HEAD YNDX YDEX VKCO MAIL OZON POSI",
}
SECTOR={s:k for k,items in SECTORS.items() for s in items.split()}
ISSUER={"SBERP":"SBER","SNGSP":"SNGS","TATNP":"TATN"}


def grid():
    for f in FEES:
        for p in ("all","A","B","2022"):
            for side in ("both","long","short"):
                yield Test(p,f,side=side,version="vcp")
        for case in ("double","block22","no_rights","matched"):
            yield Test("all",f,version="vcp",case=case)


def quote(s,terms,row,capacity):
    lot,tick=terms
    return SimpleNamespace(lot=lot,tick=tick,available=capacity,open=D(str(row)) if row else None,
                           sector=SECTOR.get(s,s),observed=bool(row))


class Feed:
    def __init__(self,a,local):
        self.local,self.archive=local,a
        self.cache={}
        self.fills={}
        self.terms={}
        self.checks=set()

    def read(self,s,d,mode):
        if s in NAMES:
            return self.local.rows(s,d)
        key=s,d,mode
        if key not in self.cache:
            if mode=="full":
                values=full(self.archive,s,d)
            else:
                until={"signal":"16:59","entry":"10:30","exit":"10:59"}[mode]
                values=minute(self.archive,s,d,"10:00",until)
            h=hours(d,primary=True)
            self.cache[key]=original(s,d,[r for r in values if h.contains(r[0])])
        return self.cache[key]

    def use(self,s,d,mode,terms):
        rows=self.read(s,d,mode)
        if not compatible(rows,*terms):
            self.checks.add((s,d))
        self.fills[s,d]=rows
        self.terms[s,d]=terms

    def rows(self,s,d):
        return self.fills[s,d]


def observations(data,tape,ex):
    days=data["dates"]
    orders=defaultdict(dict)
    verified=[]
    for i,d,s,side in candidates(data):
        key=s+"/"+d
        day=days[i+1] if i+1<len(days) else None
        note=dict(source=key,symbol=s,day=d,side=side,entry=day,lot=None,tick=None,volume=None,
                  bars=None,valid=None,reason="",source_type="М5" if s in NAMES else "Кратность")
        verified.append(note)
        if not day or not overnight(d,day):
            note["reason"]="Срок"
            continue
        prev=tape.read(s,d,"signal")
        params=conditions(s,day) if s in NAMES else infer(prev)
        if not params:
            note["reason"]="Мало минут"
            continue
        start=tape.read(s,day,"entry")
        prev_vol=next((b[4] for b in prev if b[0]=="10:00"),0)
        op=next((r[1] for r in start if r[0]=="10:00"),None)
        note.update(lot=params[0],tick=str(params[1]),volume=prev_vol,bars=len(prev),valid=compatible(start,*params))
        if d in ex[s] or days[i-1] in ex[s]:
            note["reason"]="Отсечка"
        elif not op or not prev_vol:
            note["reason"]="Нет открытия или объёма"
        else:
            orders[d][s]=(side,quote(s,params,op,prev_vol))
    return orders,verified


class Universe:
    def __init__(self,data,orders,events):
        self.orders=orders
        self.main=set(data["dates"])
        self.number={d:i for i,d in enumerate(data["dates"])}
        self.settled=settlements(data["dates"])
        self.rows={s:{d:dict(high=h,low=l,open=o) for d,(o,h,l,*_) in series.items()}
                   for s,series in data["series"].items()}
        self.prices=defaultdict(dict)
        for s,r in data["series"].items():
            for d,v in r.items():
                self.prices[d][s]=D(str(v[3]))
        self.rights=defaultdict(dict)
        for x in events:
            if x["evidence"]!="масштаб":
                self.rights[x["ex"]][x["symbol"]+x["record"]]=SimpleNamespace(
                    symbol=x["symbol"],per_share=D(x["value"]),level=x["evidence"])
        self.history=[]

    def actions(self,t,side):
        return {}

    def schedule(self,t):
        return self.history


class Book(Portfolio):
    def __init__(self,v,tape,t):
        super().__init__(v,tape,t)
        self.issued={}
        self.notices=[]

    def decide(self,d,closes):
        for s in self.book:
            if d in self.v.main and self.v.number[d]+1>=self.turn_due[s]:
                self.exit.setdefault(s,"Сигнал")
        used={ISSUER.get(s,s) for s in self.book}
        for s,(side,q) in self.v.orders.get(d,{}).items():
            if self.t.side==("short" if side>0 else "long"):
                continue
            issuer=ISSUER.get(s,s)
            if issuer in used:
                self.notices.append(dict(day=d,symbol=s,reason="Эмитент уже занят"))
                continue
            self.issued[s]=q
            self.pending[s]=(side,"pa_turn",d,closes[s]*(1-D(".04")*side))
            used.add(issuer)

    def execute(self,d,s,task):
        p=task[0] if task else self.book[s]
        if d not in self.v.rows[s]:
            self.notices.append(dict(day=d,symbol=s,reason="Нет торгов, позиция остаётся"))
            return
        row=self.v.rows[s][d]
        crossing=(D(str(row["low" if p.side>0 else "high"]))-p.stop)*p.side<=0
        if task or crossing or s in self.exit:
            mode="entry" if task else "exit"
            if crossing or not task and self.exit.get(s)!="Сигнал":
                mode="full"
            self.tape.use(s,d,mode,(p.lot,p.tick))
        super().execute(d,s,task)

    def simulate(self):
        v=self.v
        v.history=[]
        self.tape.fills.clear()
        self.tape.terms.clear()
        lo,hi={"all":("2017-02-01","2026-12-26"),"A":("2017-02-01","2021-12-31"),
               "B":("2022-01-01","2026-12-26"),"2022":("2022-01-01","2022-12-31")}[self.t.period]
        dates=sorted(d for d in v.prices if lo<=d<=hi)
        series=[]
        for d in [max(x for x in v.prices if x<lo),*dates]:
            main=d in v.main and d>=lo
            bars={}
            if main:
                for s,p in self.book.items():
                    params=conditions(s,d) if s in NAMES else (p.lot,p.tick)
                    mark=v.rows[s].get(d,{}).get("open")
                    bars[s]=quote(s,params,mark,0)
                for s in self.pending:
                    bars[s]=self.issued[s]
            rights={k:x for k,x in v.rights.get(d,{}).items() if self.t.case!="no_rights" and
                    (self.t.case!="matched" or x.level in ("М5","оба","Эмитент"))}
            sess=SimpleNamespace(main=main,bars=bars,dividends=rights)
            v.history.append((d,v.prices[d],sess))
            series.append(self.tick(d,v.prices[d],sess))
        return series


def run(download=False,verify=False):
    if digest(DOC.read_text(encoding="utf8"))!=PROTOCOL:
        raise ValueError("Протокол")
    cfg=dict(protocol=PROTOCOL,panel=PANEL_KEY,tests=[t.key for t in grid()],
             terms="prior.10-1659",volume="prior.10",strategy="vcp",version=2,
             revisions=sorted(exit_rights.CONFIRMED.items()),fees_2017="lower")
    root=HOME/digest(cfg)
    root.mkdir(parents=True,exist_ok=True)
    save(root/"registration.json",encode(cfg))
    a=Archive(HOME/"iss",offline=not download)
    data=inputs()
    evidence,issues=scale(data,a)
    events,quality,ex=exit_rights.events(data,source()[2])
    results={}
    with ExitStack() as stack:
        feed=Feed(a,Tape(stack))
        orders,terms=observations(data,feed,ex)
        market=Universe(data,orders,events)
        print("Параметры",Counter(x["reason"] for x in terms),flush=True)
        for t in grid():
            account=Book(market,feed,t)
            days=account.simulate()
            counts,deals=shorts.verify(market,feed,t,days,terms_at=lambda s,d:feed.terms[s,d])
            stats=shorts.score(t,days,counts,deals)
            stats.update(model="vcp",key=t.key,reference=None)
            result=plain(dict(days=days,notices=account.notices))
            path=root/(digest(t.key)+".z")
            if not verify:
                save(path,zlib.compress(encode(result),level=2))
            if json.loads(zlib.decompress(path.read_bytes()))!=result:
                raise ValueError("Изменился счёт "+t.key)
            stats.update(proof=digest(result))
            results[t.key]=stats
            print(t.key,stats["buys"],stats["opened"],flush=True)
        summary=plain(dict(registration=root.name,results=results,terms=terms,scale=evidence,issues=issues,
                  conflicts=sorted(feed.checks),payments=events,calendars=quality,quotes=digest(a.requests)))
    if not verify:
        save(root/"study.json",encode(summary))
        save(HOME/"wide2",root.name.encode())
    if (root/"study.json").read_bytes()!=encode(summary):
        raise ValueError("Изменился снимок")
    print("OK",digest(summary),summary["conflicts"])


if __name__=="__main__":
    run("--download" in sys.argv,"--verify" in sys.argv)
