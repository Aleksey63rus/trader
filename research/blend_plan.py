"""М6–М8. Сетка испытаний и изолированный журнал М2."""
from dataclasses import dataclass
from typing import Literal

from market_data.snapshots import ROOT, digest, encode
from research.m1 import save
from research.m5_seven_protocol import NAMES, POLICY, WINDOWS, CAPITAL, StudyExperiment, StudyPlan
from research.continuous_plan import inputs
from research.m678_data import context
from scenario_journal import ledger
from scenario_journal.contracts import Command

VERSION = "blend-1"
HOME = ROOT / "data/research/m678_blend_20261228"
BOOK = ROOT / "data/journals/m678/blend.sqlite"
DOC = ROOT / "docs/M678_BLEND_PROTOCOL.md"
SOURCE = "2a0d7eb30ad7c190bcd911a81c5288e1b85b94450daf0222e0d78a11d53c8713"
PERIODS = {"all": ("2017-02-01","2026-12-26"), "2022": ("2022-01-01","2022-12-31"),
           "A": ("2017-02-01","2021-12-31"), "B": ("2022-01-01","2026-12-26")}
CORE = {"average": ("average",), "channel": ("channel",), "pair": ("average","channel"),
        "trend": ("average","channel","momentum")}
EXTRAS = {"": (), "_mean": ("mean",), "_strength": ("strength",), "_both": ("mean","strength")}
MODELS = {"hold": (), "cash": (), "momentum": ("momentum",), "mean": ("mean",),
          "strength": ("strength",), "other": ("mean","strength"),
          **{k+s:v+extra for k,v in CORE.items() for s,extra in EXTRAS.items()}}
CHECK = ("average","channel","pair","average_both","pair_mean","pair_strength","pair_both")
STRESS = ("cost","strict","price","short","long",*("no-"+s for s in NAMES))
MODS = {"pair": ("confirm","reverse"), "average_both": ("pool","weighted"),
        "pair_both": ("confirm","reverse","pool","weighted")}
FILTERS = ("vol","corr","half","regime","primary")
FIELDS = ("net_pct","drawdown_pct","final","daily_proof","fees","friction","buys","income","slices")
DRAWS, TESTS, SEED, BLOCK = 250000, 2000, 20261228, 20


class Design(StudyExperiment):
    code: Literal["blend-1"]


class Registration(StudyPlan):
    body: Design


@dataclass(frozen=True)
class Trial:
    period: str
    model: str
    mode: str = "base"

    @property
    def key(self):
        return "/".join((self.period,self.model,self.mode))

    @property
    def variant(self):
        return self.mode if self.mode in ("cost","price","strict") else "volume"

    @property
    def names(self):
        return tuple(s for s in NAMES if self.mode!="no-"+s)


def grid(p):
    for m in MODELS:
        yield Trial(p,m)
    for m,extras in MODS.items():
        for v in extras+FILTERS:
            yield Trial(p,m,v)
    if p!="2022":
        for v in STRESS:
            for m in CHECK:
                yield Trial(p,m,v)


def pairs():
    """Всё, что проходит статистическую проверку, указано до первого расчёта."""
    for m in ("average","channel","momentum","mean","strength"):
        yield (m,"base","hold")
    for m,refs in {
        "pair": ("average","channel","average_both"),
        "trend": ("pair",), "average_both": ("average",), "pair_mean": ("pair",),
        "pair_strength": ("pair",), "pair_both": ("pair","average_both","pair_mean","pair_strength"),
        "trend_both": ("pair_both",), "channel_both": ("channel",),
        "channel_mean": ("channel",), "channel_strength": ("channel",),
        "average_mean": ("average",), "average_strength": ("average",)
    }.items():
        for ref in refs:
            yield (m,"base",ref)
    for m,extras in MODS.items():
        for mode in extras+FILTERS:
            yield (m,mode,m)


def source():
    raw,_,key = inputs()
    if key!=SOURCE or raw[3]["context"]["captured"] or context()["captured"]:
        raise ValueError("Изменился снимок М5 или состав фактических карт TE. Нужна новая регистрация")
    return raw


def spec():
    return dict(protocol=digest(DOC.read_text(encoding="utf8")),version=VERSION,source=SOURCE,
                periods=PERIODS,symbols=NAMES,capital=CAPITAL,models=MODELS,windows=WINDOWS,
                costs={m:POLICY[m].model_dump(mode="json") for m in ("base","cost","strict")},
                trials=[t.key for p in PERIODS for t in grid(p)],fields=FIELDS,comparisons=list(pairs()),
                tests=TESTS,draws=DRAWS,block=BLOCK,seed=SEED)


def register(home=HOME,book=BOOK):
    plan = spec()
    key = digest(plan)
    home.mkdir(exist_ok=True,parents=True)
    save(home/(key+".json"),encode(plan))
    streams = {}
    for p,(first,last) in PERIODS.items():
        for part in ("main","sensitivity"):
            trials = [t.key for t in grid(p) if group(t)[1]==part]
            if not trials:
                continue
            record = Design(kind="experiment",idea=f"Объединение на одном счёте {p} {part}",
                    code=VERSION,universe_on="2026-12-28",symbols=list(NAMES),
                    parameters=dict(registration=key,source=SOURCE,count=len(trials),holdout=False),
                    cost_model="Расходы на исполненные лоты и проверка объёма по протоколу М5",
                    periods=[dict(name=p,start=first,end=last)],metrics=list(FIELDS))
            cmd = Registration(job=f"blend-{key}-{p}-{part}",body=record)
            streams[p,part] = ledger.submit(book,cmd)["stream"]
    return key,streams


def group(t):
    return t.period, "sensitivity" if t.mode in STRESS else "main"


def record(stream,t,stats=None,error=None,book=BOOK):
    h = ledger.history(book,stream)
    values = {k:stats[k] for k in FIELDS} if stats else {}
    for e in h["events"][1:]:
        x=e["body"]
        if x["status"]=="finished" and x["parameters"]["trial"]==t.key:
            if x["metrics"]!=values:
                raise ValueError("Есть другая попытка "+t.key)
            return
    old = h["summary"]["head"]
    body = dict(kind="attempt",code=VERSION,parameters=dict(trial=t.key),metrics=values,
                status="failed" if error else "finished",note=error or "Включая остановку 2022 года на полном счёте")
    ledger.submit(book,Command(job="blend-"+digest([old,body]),previous=old,body=body))


def audit(streams,results,book=BOOK):
    failures,done = [],set()
    for stream in streams.values():
        for e in ledger.history(book,stream)["events"][1:]:
            b=e["body"]
            name=b["parameters"]["trial"]
            if b["status"]!="finished":
                failures.append([name,b["note"]])
                continue
            if name in done or b["metrics"]!={k:results[name][k] for k in FIELDS}:
                raise ValueError("Неверная регистрация "+name)
            done.add(name)
    if done!=set(results):
        raise ValueError("Не совпали попытки")
    return failures,ledger.audit(book)


if __name__=="__main__":
    source()
    key,streams=register()
    print(key,len(spec()["trials"]),len(list(pairs())),ledger.audit(BOOK))
