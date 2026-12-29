"""После просмотра основных итогов. VCP только на покупку как добавка к PA в зоне."""
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape
from backtesting.horizon import Account,Venue
from backtesting.pa_moex import Test
from market_data.snapshots import digest,encode,ROOT
from research.horizon import (Plan,Command,calculate,HOME,VERSION,FIELDS,PREVIOUS,STUDY,
                              load,PANEL_KEY,grid as main_grid)
from research.m1 import save
from research.pa_moex import DATES,FEES,STRESS,file
from research.short_plan import NAMES,source,attempt,audit,ledger

BOOK = ROOT/"data/journals/m678/horizon_extra.sqlite"
PRIMARY = "ad560167d829544f93740a71f6b8c84e4e7960ffb06f1be43fab68d54928402a"


class Basket(Account):
    def __init__(self,market,tape,t):
        super().__init__(market,tape,replace(t,version="add"))

    def decide(self,d,closes):
        super().decide(d,closes)
        for s,row in self.v.panel.get(d,{}).items():
            if (s not in NAMES or s==self.t.omit or row["vcp"]!=1 or s in self.pending or
                s in self.book or s in self.long.get(d,{}) or s in self.short.get(d,{}) or
                (s,d) in self.v.blocked or (s,self.v.previous.get(d)) in self.v.blocked):
                continue
            self.pending[s]=(1,"pa_turn",d,closes[s]*D(".96"))


def grid():
    for fee in FEES:
        for side in ("both","long"):
            for p in DATES:
                if side=="long" and p!="all":
                    yield Test(p,fee,side=side,version="add")
                yield Test(p,fee,side=side,version="basket")
        for case in STRESS:
            yield Test("all",fee,case=case,version="basket")


def primary():
    folder=HOME/(HOME/"registration").read_text()
    study=json.loads((folder/"study.json").read_bytes())
    if digest(study)!=PRIMARY or set(study["results"])!={t.key for t in main_grid()}:
        raise ValueError("Неверная основная серия")
    return folder,study


def run(verify):
    _,study=primary()
    data,key=load()
    old=json.loads((PREVIOUS/(PREVIOUS/"registration").read_text()/"study.json").read_bytes())
    if digest(old)!=STUDY or key!=PANEL_KEY:
        raise ValueError("Проверьте PA-RU-1 и матрицу")
    cfg=dict(primary=PRIMARY,after_review=True,rule="После базовых сигналов и PA в зоне разрешить VCP вверх",
             tests=[x.key for x in grid()])
    key=digest(cfg)
    folder=HOME/key
    (folder/"runs").mkdir(parents=True,exist_ok=True)
    save(folder/"registration.json",encode(cfg))
    plan=Plan(kind="experiment",code=VERSION,idea=cfg["rule"],universe_on="2026-12-29",symbols=list(NAMES),
        parameters=dict(registration=key,holdout=False),metrics=list(FIELDS),
        periods=[dict(name=p,start=a,end=b) for p,(a,b) in DATES.items()],cost_model="Те же условия М4 и БКС")
    stream=ledger.submit(BOOK,Command(job="extra-"+key,body=plan))["stream"]
    market=Venue(source(),old["records"],data,{})
    results={}
    with ExitStack() as stack:
        tape=Tape(stack)
        for t in grid():
            try:
                row,buf=calculate(market,tape,t,{},account_type=Basket if t.version=="basket" else Account)
                ref=replace(t,version="add").key
                base=row if t.version=="add" else old["results"].get(ref) or results[ref]
                row.update(reference=ref,delta=round(row["net_pct"]-base["net_pct"],6),
                           dd_delta=round(row["drawdown_pct"]-base["drawdown_pct"],6))
                if not verify:
                    save(file(folder,t),zlib.compress(buf,level=2))
                    attempt(stream,t,row,book=BOOK,code=VERSION,fields=FIELDS)
                if zlib.decompress(file(folder,t).read_bytes())!=buf:
                    raise ValueError("Различаются счета")
                results[t.key]=row
            except Exception as exc:
                if not verify:
                    attempt(stream,t,error=str(exc)[:500],book=BOOK,code=VERSION,fields=FIELDS)
                raise
    failed,log=audit({key:stream},results,BOOK,fields=FIELDS)
    addon=dict(results=results,ledger=log,failed=failed,admission=False,registration=key,primary=PRIMARY)
    if not verify:
        save(folder/"study.json",encode(addon))
        save(HOME/"addon",key.encode())
    if (folder/"study.json").read_bytes()!=encode(addon):
        raise ValueError("Различается дополнение")
    print(key,digest(addon),len(results),len(failed))


if __name__=="__main__":
    run("--verify" in sys.argv)
