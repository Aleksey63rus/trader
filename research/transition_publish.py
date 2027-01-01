"""H11. Публикация проверенного отчёта и автономного комплекта для приёмки."""
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from market_data.m5_iss import THROUGH
from market_data.snapshots import digest, encode, checksum
from research.m1 import save
from research.target_publish import flat
from research.transition_config import PROTOCOL, read
from research.transition_check import STUDY, MINUTES, verify
from web.routers.transition import FILES, RELEASE, edition, render


def details(study, k):
    for key, packet in study["details"].items():
        for r in packet.get(k, []):
            yield dict(account=key,**r)


def charts(y, study):
    marks = defaultdict(list)
    def add(q,d,**kw):
        if d and d.startswith("2026"):
            marks[q["symbol"],d].append(dict(side=q["side"],**kw))
    for q in y["returns"]:
        add(q,q["day"],kind="return",value=q["level"],outer=q["outer"],lag=q["lag"],
            pa=q["pa"],**study["rooms"]["investor"][q["id"]])
        add(q,q["check"],kind="held" if q["held"] else "lost",value=q["level"])
        add(q,q["outer_held"],kind="outer",value=q["outer"])
    for q in y["tests"]:
        add(q,q["day"],kind="test",value=q["ref"],pa=q["test_pa"],parent=q["source_pa"],
            **study["rooms"]["investor"][q["id"]])
    out = defaultdict(list)
    for q in y["timeline"]:
        d,s = q["day"],q["symbol"]
        if d.startswith("2026"):
            fields = ("day","open","high","low","close","relative","w1","d1","h8","h4",
                      "top","bottom","warning","cross","pa","center","value","week","time8","time4")
            out[s].append([round(q[k],6) if isinstance(q[k],float) else q[k] for k in fields]
                          + [marks[s,d]])
    return out


def publish():
    a = read("study",STUDY)
    y = read("signals",a["source"])
    frames = read("frames",y["frames"])
    minutes = read("minutes",MINUTES)
    verdict, pairs = verify(a,y,minutes)
    plans = [dict(q,**a["rooms"]["investor"][i], trader_room=a["rooms"]["trader"][i]["net_room"])
             for i,q in y["cards"].items()]
    equity = [dict(account=key,day=d,nav=v) for key,points in a["curves"].items()
              for d,v in zip(a["dates"][key.split("/")[0]],points,strict=True)]
    tables = {
        "accounts.csv":[dict(account=k,**r) for k,r in a["scores"].items()],
        "verdict.csv":verdict, "stress.csv":a["stress"], "groups.csv":a["groups"],
        "plans.csv":plans, "history.csv":y["timeline"], "coverage.csv":frames["audit"],
        "returns.csv":y["returns"], "tests.csv":y["tests"], "observations.csv":y["sample"],
        "minutes.csv":minutes["examples"], "tape.csv":minutes["log"], "requests.csv":minutes["requests"],
        "positions.csv":list(details(a,"trades")), "stops.csv":list(details(a,"changes")),
        "orders.csv":list(details(a,"decisions")), "equity.csv":equity,
        "matched.csv":pairs, "pairs.csv":a["pairs"], "turns.csv":a["turns"],
        "excluded.csv":a["omitted"]
    }
    if set(tables)!=set(FILES) or not all(tables.values()):
        raise ValueError("Неверный комплект CSV H11")
    focus = ("control","base","main","fixed","soft","aligned","hard","gate8","early")
    result = dict(version="transition-1",through=THROUGH,admission=False,protocol=PROTOCOL,study=STUDY,
        minute_key=MINUTES,results=a["labels"],scores=a["scores"],verdict=verdict,matched=pairs,
        stress=a["stress"],verified=a["verified"],minutes=minutes["examples"],charts=charts(y,a),
        coverage=y["coverage"],counts=y["counts"],sizes={k:len(v) for k,v in tables.items()},
        dates={k:a["dates"][k] for k in ("C","all")},
        equity={k:v for k,v in a["curves"].items() if k.split("/")[-1] in focus},
        groups=[q for q in a["groups"] if q["account"].endswith("/both/main")],
        trades=a["details"]["all/investor/both/main"]["trades"],
        moves=a["details"]["all/investor/both/main"]["changes"])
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
    output = folder/"Investor_H11.html"
    if output.exists() and key not in output.read_text(encoding="utf8"):
        raise ValueError("В каталоге уже есть другой выпуск")
    output.write_bytes(html.encode("utf8"))
    path = folder/"H11_CSV.zip"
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
