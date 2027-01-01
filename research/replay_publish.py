"""H13. Проверка и публикация в отдельный локальный каталог."""
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import checksum,digest,encode
from research.m1 import save
from research.pulse_config import read as h12
from research.pulse_release import STUDY
from research.replay_config import PROTOCOL
from research.replay_check import after_exit
from research.replay_extra import load
from research.replay_release import PRIMARY,EXTRA
from research.replay_sources import Minutes
from research.rotation_mix import inputs
from research.rotation_tape import tapes
from research.target_publish import flat
from web.routers.replay import FILES,RELEASE,edition,render


def merge(a,b,fields):
    items = {}
    for row in a+b:
        k = tuple(row[f] for f in fields)
        if k in items and row!=items[k]:
            raise ValueError("Расхождение источников "+str(k))
        items[k] = row
    return [items[k] for k in sorted(items)]


def check_samples(a,extra):
    if (a["protocol"]!=PROTOCOL or a["previous"]!=STUDY or extra["previous"]!=PRIMARY
            or len(a["scores"])!=564 or len(a["controls"])!=36 or len(extra["checks"])!=18):
        raise ValueError("Другие срезы")
    identity = {}
    methods = defaultdict(set)
    for r in a["pairs"]:
        key = (r["account"],r["id"])
        fields = [r[k] for k in ("entry","side","price","qty","sl","risk")]
        if identity.setdefault(key,fields)!=fields or r["method"] in methods[key]:
            raise ValueError("Не совпадают входы")
        methods[key].add(r["method"])
    if len(methods)!=3043 or any(v!={"base","cost","half","fixed"} for v in methods.values()):
        raise ValueError("Не все выходы")
    for row in a["turns"]:
        if row["warning"]>=row["exit"][:10] or row.get("entry","9999")[:10]<=row["exit"][:10]:
            raise ValueError("Нарушена последовательность переворота")
    for row in extra["trades"]:
        if row["owner"]!="sweep" and not "11:00"<=row["entry"][11:]<f'11:{row["window"]:02}':
            raise ValueError("Нарушен срок заявки")


def snippets(book,sessions,m):
    # Доступны открытие, диапазон и объём. Не восстанавливаем путь внутри минуты.
    source = Minutes(m)
    proofs = {(t["symbol"],t["day"]):t["proof"] for t in sessions}
    out = {}
    for t in book["trades"]:
        s = t["symbol"]
        tags = [t["entry"],t["touch"] or t["first_fill"],t["first_fill"],t["exit"]]
        clip = {}
        for stamp in set(tags):
            d,tag = stamp.split()
            data = source.get(s,d)
            if source.log[s,d]["proof"]!=proofs[s,d]:
                raise ValueError("Другие минуты "+s+d)
            j = next(i for i,r in enumerate(data) if r[0]==tag)
            clip.update({d+" "+r[0]:r[1:] for r in data[max(j-7,0):j+8]})
        out[t["id"]] = [[k,*clip[k]] for k in sorted(clip)]
    return out


def publish():
    a,extra = load("study",PRIMARY),load("extra",EXTRA)
    check_samples(a,extra)
    prior = h12("study",STUDY)
    key = "C/investor/both/mm/base"
    book = a["books"][key]
    sessions = merge(a["sessions"],extra["sessions"],["symbol","day"])
    requests = merge(a["requests"],extra["requests"],["file"])
    def details(k):
        return [dict(account=acc,**q) for acc,b in a["books"].items() for q in b[k]]
    _,m,_ = inputs()
    tapes(m)
    follow = [dict(account=acc,**after_exit(t,m.calendar,m.number,m.tape[t["symbol"]]))
              for acc,b in a["books"].items() if acc.endswith(("/mm/base","/mm/noPL"))
              for t in b["trades"]]
    if len(follow)!=3043:
        raise ValueError("Неполная диагностика")
    tables = {
        "after.csv":follow,
        "accounts.csv":[dict(account=k,**v) for k,v in a["scores"].items()],
        "decision.csv":a["decision"],"sessions.csv":sessions,"requests.csv":requests,
        "entries.csv":a["orders"],"orders.csv":details("orders"),"trades.csv":details("trades"),
        "moves.csv":details("moves"),"fills.csv":details("fills"),
        "equity.csv":[dict(account=k,day=d,nav=n) for k,values in a["curves"].items()
                      for d,n in zip(a["dates"][k.split("/")[0]],values,strict=True)],
        "pairs.csv":a["pairs"],"paired.csv":a["paired"],"turns.csv":a["turns"],
        "levels.csv":a["patterns"],"warnings.csv":a["warnings"],"fresh.csv":a["fresh"],
        "validation.csv":prior["forecast"]["predictions"],"omitted.csv":a["omitted"],
        "waiting.csv":extra["rows"],"waiting_trades.csv":extra["trades"],"detail.csv":a["dense"],
        "controls.csv":[dict(account=q,comparison=k) for k,ids in
                        (("H12",a["controls"]),("H13",extra["checks"])) for q in ids]}
    if set(tables)!=set(FILES) or not all(tables.values()):
        raise ValueError("Неполная выгрузка")
    total = Counter(t["source"] for t in sessions)
    if len(sessions)!=4805 or sum(q["minutes"] for q in sessions)!=2261298:
        raise ValueError("Охват минут")
    result = dict(version="replay-1",through=THROUGH,admission=False,protocol=PROTOCOL,
        study=PRIMARY,extra=EXTRA,results=a["labels"],scores=a["scores"],modes=a["modes"],
        decision=a["decision"],waiting=extra["rows"],sizes={k:len(v) for k,v in tables.items()},
        counts=dict(minutes=sum(q["minutes"] for q in sessions),stocks=len({t["symbol"] for t in sessions}),
                    local=total["SQLite"],remote=total["ISS"],warnings=len(a["warnings"]),
                    held=sum(r["wait"] for r in a["warnings"]),strong=sum(r["strong"] for r in a["warnings"])),
        pairs=[t for t in a["pairs"] if t["account"]==key],paired=a["paired"],fresh=a["fresh"],
        checks=a["dense"],turns=[r for r in a["turns"] if "/mm/" in r["account"]],
        orders=[q for q in a["orders"] if q["account"]=="C/investor/both/hh/base"],
        patterns=a["patterns"],validation=prior["forecast"]["summary"],
        curves={k:v for k,v in a["curves"].items() if k.endswith(("/base","/noPL")) and
                ("/mm/" in k or "/hh/" in k)},dates={k:a["dates"][k] for k in ("C","all","2022")},
        minutes=snippets(book,sessions,m),trades=book["trades"],moves=book["moves"],fills=book["fills"],
        after=[q for q in follow if q["account"]==key])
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
    output = folder/"Investor_H13.html"
    if output.exists() and key not in output.read_text(encoding="utf8"):
        raise ValueError("В каталоге уже есть другой выпуск")
    output.write_bytes(html.encode("utf8"))
    path = folder/"H13_CSV.zip"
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
