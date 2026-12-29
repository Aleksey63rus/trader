"""H2. Датированные решения по первому снимку М5. Изменений старых записей нет."""
from contextlib import closing
from datetime import date, datetime, timedelta
import json
import sys
import zlib

from market_data import m5_forward as m5
from market_data.m5_iss import Archive,rows,valid
from market_data.snapshots import ROOT,now,readonly,digest,encode
from research.exit_study import DOC,PROTOCOL
from research.exit_data import inputs,NAMES,PANEL_KEY
from research.horizon_index import ROUTE
from research.m1 import save
from trend_models.horizon import regime,vcp
from trend_models.pa_levels import read
from trend_models.price_action import candles

FOLDER=ROOT/"data/journals/m678/exit_forward"
ACTIVE="active.json"
MODELS=("vcp","pa","regime")


def configuration(folder):
    plan=json.loads((folder/ACTIVE).read_bytes())
    if (plan["protocol"]!=PROTOCOL or plan["panel"]!=PANEL_KEY or
            digest(DOC.read_text(encoding="utf8"))!=PROTOCOL or plan["version"]!=1):
        raise ValueError("Отличается план наблюдения")
    return plan


def enable(folder=FOLDER):
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/ACTIVE).exists():
        meta=m5.settings(m5.STORE)
        stamp=now()
        plan=dict(protocol=PROTOCOL,panel=PANEL_KEY,version=1,created=stamp.isoformat(),
                  after=max(meta["embargo"],(stamp.date()-timedelta(days=1)).isoformat()),
                  symbols=list(NAMES),m5=meta["plan"],models=list(MODELS))
        save(folder/ACTIVE,encode(plan))
    return configuration(folder)


def journal(folder=FOLDER):
    plan=configuration(folder)
    parent=digest(plan)
    records=[]
    for path in sorted(folder.glob("????-??-??.json")):
        row=json.loads(path.read_bytes())
        if (row["day"]!=path.stem or row["parent"]!=parent or row["plan"]!=digest(plan)
            or row["proof"]!=digest({k:v for k,v in row.items() if k!="proof"})):
            raise ValueError("Не подтверждена последовательность")
        records.append(row)
        parent=row["proof"]
    return plan,records


def eligible(day,stamp,after):
    d=date.fromisoformat(day)
    deadline=datetime.combine(d+timedelta(days=1),datetime.min.time())+timedelta(hours=9)
    return day>after and d<stamp.date() and stamp<deadline


def bar(row,day):
    # Для дневного сигнала достаточно совпадения OHLCV с минутами. Сплошные 520 минут не требуются.
    if "daily" not in row or not row.get("main") or not row["main"]["NUMTRADES"]:
        return None
    daily=row["daily"].get(day+" 00:00:00")
    ticks=[b for _,b in sorted(row["minutes"].items())]
    if (not valid(daily) or not ticks or not all(valid(x) for x in ticks) or
        (ticks[0]["open"],max(x["high"] for x in ticks),min(x["low"] for x in ticks),
         ticks[-1]["close"],sum(t["volume"] for t in ticks))!=tuple(daily[k] for k in
         ("open","high","low","close","volume"))):
        return None
    return [daily[k] for k in ("open","high","low","close","volume","value")]


def predict(history,mode):
    if len(history)<122:
        return None
    bars=candles((d,*r[:4]) for d,r in history)
    n=len(bars)-1
    info=read(bars,n,set())
    pa=info["side"] if info and info["pa"] and info["zone"] else 0
    liquid=sorted(x[1][5] for x in history[-20:])
    side=vcp(bars,[r[4] for _,r in history],n) if liquid[9]+liquid[10]>=100_000_000 else 0
    selected=(pa or side) if mode is not None and mode==(pa or side) else 0
    return dict(vcp=side,pa=pa,regime=selected)


def outcomes(records):
    days=[x for x in records if x["main"]]
    output=[]
    for i,r in enumerate(days):
        if r["status"]!="timely":
            continue
        for s,x in r["items"].items():
            if not x["votes"]:
                continue
            for method,side in x["votes"].items():
                if not side:
                    continue
                result=dict(day=r["day"],symbol=s,method=method,side=side,stamp=r["stamp"],
                            state="pending",movement=None,until=None)
                window=days[i+1:i+6]
                if len(window)==5:
                    samples=[v["items"][s] for v in window]
                    result["until"]=window[-1]["day"]
                    if not all(v["bar"] for v in samples) or not samples[0]["open"]:
                        result["state"]="gap"
                    else:
                        result.update(state="done",movement=round(100*side*(
                            samples[-1]["bar"][3]/samples[0]["open"]-1),5))
                output.append(result)
    return output


def status(folder=FOLDER):
    if not (folder/ACTIVE).exists():
        return dict(enabled=False)
    plan,records=journal(folder)
    done=outcomes(records)
    return dict(enabled=True,created=plan["created"],after=plan["after"],count=len(records),
        timely=sum(r["status"]=="timely" for r in records),late=sum(r["status"]=="late" for r in records),
        decisions=sum(x["votes"] is not None for r in records if r["status"]=="timely" for x in r["items"].values()),
        latest=records[-1]["day"] if records else None,items=done,
        completed=sum(x["state"]=="done" for x in done),proof=records[-1]["proof"] if records else digest(plan))


def collect(folder=FOLDER):
    plan,recorded=journal(folder)
    cfg=m5.settings(m5.STORE)
    if plan["m5"]!=cfg["plan"]:
        raise ValueError("Неверный архив")
    first={}
    with closing(readonly(m5.STORE/m5.DB)) as db:
        parent=cfg["plan"]
        for day,meta,proof in db.execute("SELECT day,meta,proof FROM receipts ORDER BY seq"):
            meta=json.loads(meta)
            if digest([parent,meta])!=proof or day!=meta["day"]:
                raise ValueError("Порядок архива")
            parent=proof
            if day in first and meta["fingerprint"]!=first[day]["fingerprint"]:
                raise ValueError("Изменены исходные котировки "+day)
            first.setdefault(day,meta)
        if any(first[r["day"]]["fingerprint"]!=r["snapshot"] for r in recorded):
            raise ValueError("Новая версия данных")
        data=inputs()
        hist={s:[(d,data["series"][s][d]) for d in data["dates"][-160:]] for s in NAMES}
        index=data["benchmark"][-19:]
        chain={r["day"]:r for r in recorded}
        parent=digest(plan)
        previous=date.fromisoformat(m5.THROUGH)
        a=Archive(folder/"index")
        for day,meta in sorted(first.items()):
            current=date.fromisoformat(day)
            if current!=previous+timedelta(days=1):
                raise ValueError("Разрыв в архиве")
            previous=current
            if day not in chain:
                blob=db.execute("SELECT payload FROM receipts WHERE day=? ORDER BY seq LIMIT 1",(day,)).fetchone()[0]
                sample=json.loads(zlib.decompress(blob))
                if m5.receipt(sample,cfg)!=meta:
                    raise ValueError("Не совпадает первичный снимок")
                raw=sample["data"]
                main=any((v.get("main") or {}).get("NUMTRADES") for v in raw.values())
                if not main and meta["status"]=="incomplete":
                    raise ValueError("Не подтверждена сессия")
                close=None
                if main:
                    values=rows(a.get("history/"+ROUTE+".json",**{"from":day,"till":day}),"history")
                    if len(values)==1 and values[0]["TRADEDATE"]==day and values[0]["SECID"]=="IMOEX2":
                        close=values[0]["CLOSE"]
                row=dict(day=day,main=main,index=close,items={},snapshot=meta["fingerprint"],parent=parent,
                         plan=digest(plan))
                for s in NAMES:
                    row["items"][s]=dict(bar=bar(raw[s],day),open=(raw[s].get("main") or {}).get("OPEN"))
            else:
                row=chain[day]
            if row["main"]:
                index.append(row["index"])
            mode=regime(index[-20:]) if len(index)>=20 and all(index[-20:]) else None
            for s,item in row["items"].items():
                book=hist[s]
                if row["main"]:
                    if not item["bar"] or book and abs(item["bar"][0]/book[-1][1][3]-1)>.35:
                        book.clear()
                    if item["bar"]:
                        book.append((day,item["bar"]))
                if day not in chain:
                    item["votes"]=predict(book[-160:],mode) if row["main"] else None
            if day not in chain:
                stamp=now()
                row.update(stamp=stamp.isoformat(),mode=mode,
                    status="warmup" if day<=plan["after"] else "closed" if not row["main"] else
                    "timely" if eligible(day,stamp,plan["after"]) else "late")
                row["proof"]=digest(row)
                save(folder/(day+".json"),encode(row))
            parent=row["proof"]
    return status(folder)


if __name__=="__main__":
    if "--enable" in sys.argv:
        enable()
    print(collect() if "--collect" in sys.argv else status())
