"""H10. Сопоставление результатов и выпуск для проверки."""
import hashlib
from pathlib import Path
from statistics import fmean,median
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import digest,encode,checksum
from research.m1 import save
from research.rotation_mix import PROTOCOL,NAMES,CORE
from research.rotation_config import STUDY
from research.rotation_study import read,PIVOTS,MIX
from research.target_publish import flat
from web.routers.rotation import FILES,RELEASE,edition,render

DIAGNOSTIC = "01a442dade089d88a2e65e87009c1ec6e98ea7379494ce500fc29414fae904b2"


def omissions(rows):
    out = []
    for key,base in rows.items():
        version,p,t,c = key.split("/")
        if c!=CORE:
            continue
        for name in NAMES:
            if name=="F" and version=="H7":
                continue
            code = CORE+"F" if name=="F" else CORE.replace(name,"")
            alt = rows["/".join((version,p,t,code))]
            full,less = (alt,base) if name=="F" else (base,alt)
            out.append(dict(version=version,period=p,tariff=t,strategy=NAMES[name],code=name,
                with_pct=full["pct"],without_pct=less["pct"],delta=round(full["pct"]-less["pct"],5),
                with_dd=full["dd"],without_dd=less["dd"],change=round(full["dd"]-less["dd"],5),
                omit=less["pct"]>full["pct"] and less["dd"]<=full["dd"]))
    return out


def timing(events):
    for period in ("C","all","2022"):
        for lo,hi in ((1,1),(2,3),(4,10)):
            for choice in ("all","yes","no"):
                pool = [x for x in events if x["kind"]=="return" and lo<=x["lag"]<=hi
                    and (period=="all" or period=="C" and x["day"]>="2024-01-01" or
                         period=="2022" and x["day"][:4]=="2022"==x["through"][:4])
                    and (choice=="all" or x["confirmed"]==(choice=="yes"))]
                vals = [x["pct"] for x in pool if "pct" in x]
                yield dict(period=period,lo=lo,hi=hi,pa=choice,n=len(pool),filled=len(vals),
                     mean=fmean(vals) if vals else None,median=median(vals) if vals else None)


def details(study,k,lookup):
    for key,rows in study["details"].items():
        for r in rows[k]:
            ref = lookup.get(r["id"].removesuffix("/flip"))
            event = ref["kind"] if ref else "H9"
            yield dict(account=key,event=event,**r)


def publish():
    x = read("pivots",PIVOTS)
    m = read("mix",MIX)
    y = read("study",STUDY)
    z = read("diagnostic",DIAGNOSTIC)
    if y["pivots"]!=PIVOTS or z["study"]!=STUDY:
        raise ValueError("Иные основания")
    events = x["records"]
    lookup = {r["id"]:r for r in events}
    def accounts(d):
        return [dict(account=k,**r) for k,r in d.items()]
    def equity():
        for curves in (m["curves"],y["curves"]):
            for key,vals in curves.items():
                period = key.split("/")[1 if key.startswith(("H7/","H9/")) else 0]
                for day,v in zip(y["dates"][period],vals,strict=True):
                    yield dict(account=key,day=day,nav=v)
    gaps = list(timing(events))
    delta = omissions(m["accounts"])
    check = {}
    for p in ("all","C"):
        chosen = y["scores"][p+"/investor/localPA"]
        sims = [r["pct"] for r in z["permutations"] if r["period"]==p]
        issuers = [r for r in z["drops"] if r["model"]=="localPA" and r["period"]==p]
        low = min(issuers,key=lambda r:r["pct"])
        check[p] = dict(n=len(sims),median=median(sims),at_least=sum(v>=chosen["pct"] for v in sims),
                        worst=low["pct"],issuer=low["issuer"],tested=len(issuers))
    tables = {
        "mix.csv":accounts(m["accounts"]),"omissions.csv":delta,
        "variants.csv":accounts(y["scores"]),"turns.csv":y["rotations"],
        "cases.csv":events,"timing.csv":gaps,"excluded.csv":x["missing"],
        "tags.csv":[dict(id=k,**v) for k,v in x["tags"].items()],
        "ozon.csv":x["ozon"],"minute.csv":x["examples"],
        "positions.csv":list(details(y,"trades",lookup)),
        "orders.csv":list(details(y,"decisions",lookup)),
        "stops.csv":list(details(y,"changes",lookup)),
        "equity.csv":list(equity()),"stress.csv":accounts(y["sensitivity"]),
        "strata.csv":z["strata"],"draws.csv":z["permutations"],"issuers.csv":z["drops"],
    }
    if set(tables)!=set(FILES):
        raise ValueError("Неверный перечень таблиц")
    result = dict(version="rotation-1",through=THROUGH,admission=False,protocol=PROTOCOL,study=STUDY,
        results=y["labels"],scores=y["scores"],mix=m["accounts"],names=NAMES,chosen=m["chosen"],
        turns=y["rotations"],ozon=x["ozon"],examples=x["examples"],gaps=gaps,delta=delta,check=check,
        sizes={k:len(v) for k,v in tables.items()},drops=x["drops"],diagnostic=DIAGNOSTIC)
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
    save(folder/"Investor_H10.html",html.encode("utf8"))
    path = folder/"H10_CSV.zip"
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
