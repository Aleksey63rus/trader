"""Отдельные эксперименты с заёмными акциями, непересекающиеся с журналами приёмки."""
from dataclasses import dataclass
from typing import Literal
from decimal import Decimal as D

from market_data.snapshots import ROOT,digest,encode
from research.blend_plan import PERIODS,MODELS,NAMES,SOURCE,FIELDS,source,ledger,spec as previous
from research.m5_seven_protocol import StudyExperiment,StudyPlan
from research.m1 import save
from scenario_journal.contracts import Command

HOME=ROOT/"data/research/m678_shorts_20261229"
BOOK=ROOT/"data/journals/m678/shorts.sqlite"
DOC=ROOT/"docs/M678_SHORT_PROTOCOL.md"
VERSION="short-1.1"
EARLIER="4a4f806e5b539bd3aa5790b08bcd32ba35c8cd74c53453cbc6cdb57536832870"
OPTIONS=("pair","channel","average","filtered","momentum","mean","strength","average_both","pair_both","trend_both")
COSTS={"investor":("0","0.30","0"),"trader":("0.06","0.06","299"),"m4":("0.05","0.05","0")}
RATES={"base":"14","free":"0","double":"28","block22":"14"}
FAMILIES=("investor","trader","m4")
METRICS=FIELDS+("borrow","compensation","monthly","short_net","opened","blocked","long_net")


@dataclass(frozen=True)
class Case:
    period: str
    name: str
    tariff: str
    side: str = "long"
    leverage: int = 1
    sizing: str = "rules"
    case: str = "base"

    @property
    def model(self):
        return "pair" if self.name=="filtered" else self.name

    @property
    def mode(self):
        return "corr" if self.name=="filtered" else "base"

    @property
    def rate(self):
        return D(RATES[self.case])

    @property
    def reference(self):
        return f"{self.period}/{self.name}/{self.tariff}/long"

    @property
    def key(self):
        return self.reference if self.side=="long" else (
            f"{self.period}/{self.name}/{self.tariff}/{self.side}/{self.sizing}/{self.leverage}/{self.case}")


def grid():
    for p in PERIODS:
        for name in OPTIONS:
            for fee in FAMILIES:
                yield Case(p,name,fee)
                if fee=="m4":
                    continue
                for side in ("short","both"):
                    for size in ("rules","capacity"):
                        for level in (1,2):
                            yield Case(p,name,fee,side,level,size)
                            if name=="pair" and p=="all":
                                for stress in ("free","double","block22"):
                                    yield Case(p,name,fee,side,level,size,stress)


def spec():
    return dict(protocol=digest(DOC.read_text(encoding="utf8")),base=digest(previous()),source=SOURCE,
                correction="reserve_ceiling",earlier=EARLIER,
                version=VERSION,periods=PERIODS,costs=COSTS,rates=RATES,trials=[x.key for x in grid()],
                models=MODELS,fields=METRICS)


class ShortDesign(StudyExperiment):
    code: Literal["short-1.1"]


class Register(StudyPlan):
    body: ShortDesign


def group(t):
    return t.period,t.tariff,t.name


def register(home=HOME,book=BOOK):
    design=spec()
    key=digest(design)
    home.mkdir(exist_ok=True,parents=True)
    save(home/(key+".json"),encode(design))
    records={}
    for case in grid():
        if group(case) in records:
            continue
        p,fee,m=group(case)
        first,last=PERIODS[p]
        body=ShortDesign(kind="experiment",idea=f"Короткие продажи. {m}, {p}, {fee}",code=VERSION,
                         universe_on="2026-12-28",symbols=list(NAMES),
                         parameters=dict(source=SOURCE,registration=key,leverage="1x/2x",holdout=False),
                         periods=[dict(name=p,start=first,end=last)],metrics=list(METRICS),
                         cost_model="Сопоставимая модель БКС и контроль М4 по протоколу")
        cmd=Register(job="short-"+digest([key,p,fee,m]),body=body)
        records[group(case)]=ledger.submit(book,cmd)["stream"]
    return key,records


def attempt(stream,t,stats=None,error=None,*,book=BOOK,code=VERSION,fields=METRICS):
    h=ledger.history(book,stream)
    values={k:stats[k] for k in fields} if stats else {}
    for e in h["events"][1:]:
        x=e["body"]
        if x["status"]=="finished" and x["parameters"]["trial"]==t.key:
            if x["metrics"]!=values:
                raise ValueError("Повтор отличается "+t.key)
            return
    body=dict(kind="attempt",code=code,status="failed" if error else "finished",
              parameters=dict(trial=t.key),metrics=values,note=error or "Только историческая симуляция")
    head=h["summary"]["head"]
    ledger.submit(book,Command(job="short-"+digest([body,head]),previous=head,body=body))


def audit(records,results,book=BOOK,*,fields=METRICS):
    failed=[]
    done=set()
    for stream in records.values():
        for e in ledger.history(book,stream)["events"][1:]:
            event=e["body"]
            name=event["parameters"]["trial"]
            if event["status"]=="failed":
                failed.append([name,event["note"]])
            else:
                if name in done or event["metrics"]!={k:results[name][k] for k in fields}:
                    raise ValueError(name)
                done.add(name)
    if done!=set(results):
        raise ValueError("Неполный журнал")
    return failed,ledger.audit(book)


if __name__=="__main__":
    source()
    print(register()[0],len(spec()["trials"]),ledger.audit(BOOK))
