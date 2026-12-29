"""H3. Анализ чувствительности на списке по весу в IMOEX. Исполнение по часам."""
from collections import Counter
from dataclasses import replace
from decimal import Decimal as D
import json
import sys
from types import SimpleNamespace
import zlib

from backtesting.pa_moex import Test
from backtesting.pilot_metrics import plain
from market_data.snapshots import digest, encode
from research import exit_rights, shorts
from research.exit_scale import factor
from research.exit_wide import Universe, quote
from research.fractal_hours import prepare, times
from research.fractal_signals import Combined, decisions
from research.fractal_study import HOME, PROTOCOL, config, DATES, FEES, source, save
from research.pa_moex_publish import interval, sensitivity, trades

MODELS = ("add","even","steps","four","eight")


def grid():
    for f in FEES:
        for model in MODELS:
            for p in ("all","A","B","2022"):
                for side in (("both","long","short") if p=="all" else ("both",)):
                    yield Test(p,f,version=model,side=side)
            for case in ("double","block22","matched","no_rights"):
                yield Test("all",f,version=model,case=case)


class Hourly(Combined):
    entry_start = entry_end = "11:00"

    def __init__(self, v, tape, t):
        super().__init__(v, tape, t)
        self.params = {}
        self.adjusted = {}
        self.ratios = {}

    def rows(self,s,d):
        if (s,d) in self.adjusted:
            return self.adjusted[s,d]
        return self.tape.rows(s,d)

    def decide(self,d,closes):
        # При новом решении снова используем текущую биржевую шкалу.
        super().decide(d,self.v.prices[d])

    def cover(self,d):
        return f"{int(times(d)[1][:2])-1:02}:00"

    def scheduled(self, d, p):
        events = super().scheduled(d,p)
        boundary = self.v.segments[p.symbol].get(d)
        ratio = self.ratios.get((p.symbol,d),D(1))
        return [(t,replace(e,level=e.level*ratio,previous=e.previous*ratio)) for t,e in events
                if boundary and e.prior_time and e.prior_time[:10]>=boundary]

    def simulate(self):
        v = self.v
        v.history = []
        lo,hi = DATES[self.t.period]
        dates = sorted(d for d in v.prices if lo<=d<=hi)
        curve = []
        for d in [max(x for x in v.prices if x<lo),*dates]:
            main = d in v.main and d>=lo
            bars = {}
            closes = v.prices[d].copy()
            for s,p in self.book.items():
                ratio = factor(s,p.source.split("/")[1])/factor(s,d)
                if ratio==1:
                    continue
                if p.quantity*ratio!=int(p.quantity*ratio):
                    raise ValueError("Нужна обработка дробного остатка "+s+d)
                self.ratios[s,d] = ratio
                if s in closes:
                    closes[s] *= ratio
                self.adjusted[s,d] = [(r[0],*[float(D(str(x))*ratio) for x in r[1:4]],int(r[4]/ratio))
                                      for r in self.tape.rows(s,d)]
            if main:
                for s in list(self.pending):
                    if (not v.member(s,d) or not self.tape.terms.get((s,d))
                            or factor(s,d)!=factor(s,self.pending[s][2])):
                        self.notices.append(dict(day=d,symbol=s,reason="Смена состава или нет параметров"))
                        del self.pending[s]
                for s in sorted(self.book.keys() | self.pending.keys()):
                    p = self.book.get(s)
                    if p and not v.member(s,d):
                        self.exit.setdefault(s,"Сигнал")
                    rows = self.rows(s,d)
                    opening = next((r[1] for r in rows if r[0]=="10:00"),None)
                    terms = (p.lot,p.tick) if p else self.tape.terms[s,d]
                    self.params[s,d] = terms
                    bars[s] = quote(s,terms,opening,self.tape.volumes.get((s,d),0))
                    if p and not rows:
                        self.notices.append(dict(day=d,symbol=s,reason="Нет часов, сохраняем позицию"))
            rights = {k:x for k,x in v.rights.get(d,{}).items() if self.t.case!="no_rights" and
                      (self.t.case!="matched" or x.level in ("М5","оба","Эмитент"))}
            for ref, right in list(rights.items()):
                if (right.symbol,d) in self.ratios:
                    rights[ref] = SimpleNamespace(**{**vars(right),
                        "per_share":right.per_share*self.ratios[right.symbol,d]})
            session = SimpleNamespace(main=main,bars=bars,dividends=rights)
            v.history.append((d,closes,session))
            curve.append(self.tick(d,closes,session))
        return curve


def market(data, tape):
    events, quality, ex = exit_rights.events(data,source()[2])
    def eligible(s,d):
        return data["panel"].get(d,{}).get(s,{}).get("member",False)
    benchmark = dict(zip(data["dates"], data["benchmark"],strict=True))
    orders = decisions(data["series"],data["segments"],data["dates"],benchmark,ex,eligible)
    v = Universe(data,orders,events)
    v.timely, v.levels, v.atr = v.main, tape.levels, {}
    v.eligible = eligible
    v.member = lambda s,d: s in data["months"].get(d[:7],{}).get("weights",{})
    v.segments = data["segments"]
    return v


def run(verify=False):
    cfg = dict(source=config(),protocol=PROTOCOL,version="hourly-2",grid=[t.key for t in grid()])
    root = HOME/digest(cfg)
    root.mkdir(parents=True,exist_ok=True)
    save(root/"registration.json",encode(cfg))
    data, tape, scale_gaps = prepare()
    print("Часы",tape.pages,Counter(x["reason"] for x in tape.issues),flush=True)
    v = market(data,tape)
    stats, base, groups = {}, {}, {}
    print("Дни с решениями",len(v.orders),flush=True)
    for t in grid():
        account = Hourly(v,tape,t)
        days = account.simulate()
        counts,deals = shorts.verify(v,account,t,days,entry_check=lambda d,o,tag:tag=="11:00",
                                    terms_at=lambda s,d:account.params[s,d])
        score = shorts.score(t,days,counts,deals)
        raw = plain(dict(days=days,log=account.log,notices=account.notices,
                         splits=[(s,d,str(k)) for (s,d),k in account.ratios.items()]))
        path = root/(digest(t.key)+".z")
        if not verify:
            save(path,zlib.compress(encode(raw),level=2))
        if json.loads(zlib.decompress(path.read_bytes()))!=raw:
            raise ValueError("Изменился счёт "+t.key)
        end = days[-1]["day"]
        marks = {}
        for _,prices,_ in v.history:
            marks.update(prices)
        book = trades(t.key,raw["days"],marks)
        score.update(sensitivity(book,score))
        if sum((D(str(x["pnl"])) for x in book),D(0))-days[-1]["monthly"]!=days[-1]["equity"]-100000:
            raise ValueError("Баланс "+t.key)
        reference = replace(t,version="add").key
        curve = [float(x["equity"]) for x in days]
        if t.version=="add":
            base[t.key] = curve
        band = interval(curve,base[reference])
        score.update(model=t.version, key=t.key, reference=reference, proof=digest(raw),
            moves=len(account.log),notices=len(account.notices),split_days=len(account.ratios),
            delta=round((curve[-1]-base[reference][-1])/1000,6), ci_low=band["low"],ci_high=band["high"])
        stats[t.key] = score
        if t.period=="all" and t.case=="base" and t.side=="both":
            groups[t.key] = dict(book=book, log=account.log, notices=account.notices,
                curve=[(x["day"],float(x["equity"])) for x in [*days[:-1:5],days[-1]]])
            print(t.key,score["net_pct"],score["drawdown_pct"],len(book),flush=True)
    result = plain(dict(root=root.name, results=stats, groups=groups, hours=tape.audit, pages=tape.pages,
                        proof=tape.proof, issues=tape.issues, scale=scale_gaps, orders=digest(plain(v.orders))))
    if not verify:
        save(HOME/"wide.z",zlib.compress(encode(result)))
    if digest(json.loads(zlib.decompress((HOME/"wide.z").read_bytes())))!=digest(result):
        raise ValueError("Отличается панель")
    print("OK",len(stats),digest(result))


if __name__ == "__main__":
    run("--verify" in sys.argv)
