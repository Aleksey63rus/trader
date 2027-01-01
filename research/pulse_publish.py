"""H12. Проверка и автономный выпуск. Базы и необработанные страницы остаются локальными."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import digest, encode, checksum
from research.m1 import save
from research.target_publish import flat
from research.pulse_config import PROTOCOL, read
from research.pulse_release import STUDY, VOLUME, MIX
from research.transition_config import read as h11
from web.routers.pulse import FILES, RELEASE, edition, render


def verify(a, mix, v):
    if (a["mix"]!=MIX or a["volume"]!=VOLUME or a["reference"]!=mix["reference"]
            or len(a["forecast"]["samples"])!=1638 or len(a["verdict"])!=12):
        raise ValueError("Другое исследование")
    seen = Counter()
    for q in a["pairs"]:
        seen[q["period"],q["tariff"],q["id"]] += 1
    if set(seen.values())!={5} or len(seen)!=2166:
        raise ValueError("Не все парные входы")
    for q in a["forecast"]["predictions"]:
        if not q["cut"]<=q["available"]<q["until"] or q["train"]<q["prior"]:
            raise ValueError("Будущее в проверке")
    for u in mix["roll"]:
        if u["cutoff"]>=u["year"]+"-01-01":
            raise ValueError("Смена состава")
    if any(q["rvol"] is not None and (q["n"]!=20 or q["known"]<=q["start"]
            or abs(q["volume"]/q["mean"]-q["rvol"])>1e-9) for q in v["rows"]):
        raise ValueError("Неверная база")
    if len({(q["id"],q["size"],q["phase"]) for q in v["rows"]})!=len(v["rows"]):
        raise ValueError("Повтор события")
    if sum(r["minutes"] for r in v["scope"])!=sum(r["minutes"] for r in v["log"]):
        raise ValueError("Объём сверки")
    for s in ("t","t2"):
        hist = [r for r in a["forecast"]["samples"] if r["stage"]==s]
        if len(hist)!=819 or sum(q["turn"] for q in hist)!=142:
            raise ValueError("Изменение исходов")


def display(v, y):
    days = defaultdict(dict)
    for phase,items in [("return",y["returns"]),("test",y["tests"])]:
        for q in items:
            days[q["id"]] = dict(pa=q.get("pa",q.get("test_pa")),parent=q.get("source_pa"),
                lag=q["lag"],daily=q["return_vol"] if phase=="return" else q["test_vol"])
    cards = {}
    fields = ("status","start","known","volume","mean","rvol","reaction","ambiguous","gap","n","close")
    for r in v["rows"]:
        key = r["id"]+"|"+r["phase"]
        if key not in cards:
            meta = dict(days.get(r["id"],{}))
            if r["phase"]=="breach":
                # Не прикладываем к дате прокола сведения о будущем возврате.
                meta = {}
            cards[key] = dict(symbol=r["symbol"],day=r["day"],level=r["level"],phase=r["phase"],
                              side=r["side"],bars={},**meta)
        cards[key]["bars"][str(r["size"])] = [r.get(k) for k in fields]
    return cards


def publish():
    a, v, mix = read("study",STUDY),read("intraday",VOLUME),read("mix",MIX)
    verify(a,mix,v)
    y = h11("signals",v["history"])
    old = h11("study",a["reference"])
    def detail(k):
        return [dict(account=key,**row) for key,s in a["details"].items() for row in s.get(k,[])]
    f = a["forecast"]
    tables = {
        "accounts.csv":[dict(account=k,**q) for k,q in a["scores"].items()],
        "decision.csv":a["verdict"],"stress.csv":a["stress"],"scope.csv":v["scope"],
        "sessions.csv":v["log"],"requests.csv":v["requests"],"volume.csv":v["rows"],
        "summary.csv":v["summary"],"execution.csv":v["orders"],
        "signals.csv":[dict(phase=k,**r) for k in ("returns","tests") for r in y[k]],
        "events.csv":f["samples"],"validation.csv":f["predictions"],"quality.csv":f["summary"],
        "cross.csv":f["by_volume"],"choices.csv":a["choices"],"pairs.csv":a["pairs"],
        "matched.csv":a["paired"],"trades.csv":detail("trades"),"moves.csv":detail("moves"),
        "orders.csv":detail("orders"),"subsets.csv":mix["accounts"],"marginal.csv":mix["effects"],
        "selection.csv":mix["roll"],"omitted.csv":old["omitted"],"groups.csv":a["groups"],
        "equity.csv":[dict(account=k,day=day,nav=nav) for k,curve in a["curves"].items()
                      for day,nav in zip(a["dates"][k.split("/")[0]],curve,strict=True)]}
    if set(tables)!=set(FILES) or not all(tables.values()):
        raise ValueError("Неполный выпуск")
    result = dict(version="pulse-1",through=THROUGH,admission=False,protocol=PROTOCOL,
        study=STUDY,mix=MIX,volume=VOLUME,results=a["labels"],scores=a["scores"],checks=a["checks"],
        verdict=a["verdict"],paired=a["paired"],pairNames=a["pair_names"],warnings=f["summary"],
        accepted=f["accepted"],byVolume=f["by_volume"],scope=v["scope"],summary=v["summary"],
        execution=v["orders"],cards=display(v,y),stress=a["stress"],effects=mix["effects"],
        parts=mix["parts"],annual=mix["roll"],sizes={k:len(t) for k,t in tables.items()},
        curves={k:vals for k,vals in a["curves"].items() if k.split("/")[-1] in ("pulse","base","control","main","noPL")},
        dates={k:a["dates"][k] for k in ("C","all")},
        trades=a["details"]["C/investor/both/pulse"]["trades"],
        moves=a["details"]["C/investor/both/pulse"]["moves"],
        picked={q["id"]:q for q in a["choices"] if q["tariff"]=="investor" and q["day"]>="2024"})
    raw = {k:flat(rows) for k,rows in tables.items()}
    result["files"] = {k:hashlib.sha256(b).hexdigest() for k,b in raw.items()}
    key = digest(result)
    target = RELEASE/key
    target.mkdir(parents=True,exist_ok=True)
    for name,body in raw.items():
        save(target/name,body)
    save(target/"report.json",encode(result))
    marker = RELEASE/("new-"+key)
    save(marker,key.encode("ascii"))
    marker.replace(RELEASE/"published")
    if edition()[1]!=key:
        raise ValueError("Не удалось воспроизвести выпуск")
    print(key,result["sizes"])


def export(folder):
    data,key = edition()
    folder.mkdir(parents=True,exist_ok=True)
    html = render(data,True)
    output = folder/"Investor_H12.html"
    if output.exists() and key not in output.read_text(encoding="utf8"):
        raise ValueError("В каталоге уже есть другой выпуск")
    output.write_bytes(html.encode("utf8"))
    path = folder/"H12_CSV.zip"
    with ZipFile(path,"w",compression=ZIP_DEFLATED) as z:
        for name in FILES:
            src = RELEASE/key/name
            if checksum(src)!=data["files"][name]:
                raise ValueError("Изменена таблица "+name)
            z.write(src,name)
    with ZipFile(path) as z:
        if z.testzip() or {name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}!=data["files"]:
            raise ValueError("Не совпал архив")
    print(key,len(html))



if __name__=="__main__":
    if len(sys.argv)==1:
        publish()
    else:
        export(Path(sys.argv[1]))
