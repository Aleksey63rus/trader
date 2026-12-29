"""Проверка 1R на тех же входах и объёмах без реинвестирования выручки."""
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal as D
import json
import sys
import zlib

from backtesting.continuity import Tape, slice_order
from backtesting.pa_moex import Test
from market_data.m5_terms import conditions
from market_data.snapshots import digest, encode
from research.exit_report import HOME, read, FEES, inputs, file
from research.m1 import save
from risk.shorts import policy
from risk.sizing import grid

MOVES="21692c309a951083e1a14b01e5cff0162e0c127214d1dbf7e031389861cb014f"


def load():
    report=json.loads(zlib.decompress((HOME/"moves.z").read_bytes()))
    if digest(report)!=MOVES:
        raise ValueError("Движение изменилось")
    return report


def stop_at_one(tape,main,item,events,tariff,*,levels=None,stepped=False,even=True):
    entries=[(d,e) for d,e in events if e["kind"]=="entry"]
    exits=[(d,e) for d,e in events if e["kind"]=="exit"]
    s=item["symbol"]
    side=item["side"]
    start=entries[-1][0]
    when=exits[0][0]
    quantity=item["quantity"]
    entry=sum(D(e["price"])*e["quantity"] for _,e in entries)/quantity
    original=D(entries[0][1]["stop"])
    active=original
    risk=(entry-original)*side
    result=dict(tariff=tariff,source=item["source"],symbol=s,side=side,start=item["start"],end=item["end"],
        qty=quantity,net=item["net"],changed=item["net"],delta=0,armed=None,touched=None,early=None,
        before=item["exit"],after=item["exit"])
    left=quantity
    proceeds=cost=D(0)
    flows=defaultdict(list)
    for stamp,e in events:
        if e["kind"] in ("borrow","dividend"):
            flows[stamp[:10]].append(e)
    for d in main:
        if not start[:10]<=d<=item["end"][:10]:
            continue
        lot,tick=conditions(s,d)
        changes=iter(levels.get((d,side),()) if levels else ())
        change=next(changes,None)
        for stamp,o,h,l,v in tape.rows(s,d):
            dt=d+" "+stamp
            if dt<=start:
                continue
            if dt>=when and not result["touched"]:
                return result
            if result["touched"]:
                part=slice_order((stamp,o,h,l,v),left,lot,tick,policy(tariff,side<0),side<0,
                                 D("1e11") if side<0 else None)
                if not part:
                    continue
                if not result["early"]:
                    if dt>=when:
                        return result
                    result["early"]=dt
                proceeds+=part["amount"]
                cost+=part["price"]*part["quantity"]
                left-=part["quantity"]
                if left==0:
                    extra=side*(proceeds-sum(D(e["amount"]) for _,e in exits))
                    for day,book in flows.items():
                        if day>d:
                            extra+=sum(D(e["amount"])*(1 if e["kind"]=="borrow" else -side) for e in book)
                    result.update(delta=float(extra),changed=float(D(str(item["net"]))+extra),
                                  after=float(cost/quantity))
                    return result
                continue
            while change and change[0]<=stamp:
                pivot=change[1]
                newer=pivot.stop(tick,True)
                if pivot.known>start and newer and newer>0 and (newer-active)*side>0:
                    active=newer
                    result["armed"]=result["armed"] or dt
                change=next(changes,None)
            touch=D(str(l if side>0 else h))
            if (touch-grid(active,tick,up=side<0))*side<=0:
                if not result["armed"]:
                    return result
                result["touched"]=dt
            elif even and (stepped or (active-entry)*side<0):
                n=int(((D(str(h if side>0 else l))-entry)*side)//risk)
                newer=entry+side*(n-1 if stepped else 0)*risk
                if n>=1 and (newer-active)*side>0:
                    active=newer
                    result["armed"]=result["armed"] or dt
    if left!=quantity:
        raise ValueError("Недостаточная глубина проверки")
    return result


def build():
    root,report=read()
    result=load()
    main=inputs()["dates"]
    out=[]
    with ExitStack() as stack:
        tape=Tape(stack)
        for f in FEES:
            t=Test("all",f,version="add")
            raw=json.loads(zlib.decompress(file(root,t).read_bytes()))
            if digest(raw)!=report["results"][t.key]["proof"]:
                raise ValueError("Не совпал счёт")
            events=defaultdict(list)
            for row in raw["days"]:
                for e in row["events"]:
                    if e["kind"] in ("entry","exit","dividend","borrow"):
                        events[e["source"]].append((row["day"]+" "+e["time"],e))
            for x in result["records"][t.key]:
                out.append(stop_at_one(tape,main,x,events[x["source"]],f))
    return out


if __name__=="__main__":
    values=build()
    path=HOME/"fixed.json"
    if "--verify" not in sys.argv:
        save(path,encode(values))
    if path.read_bytes()!=encode(values):
        raise ValueError("Повтор отличается")
    print("OK",digest(values))
    for f in FEES:
        records=[x for x in values if x["tariff"]==f]
        print(f,len(records),sum(bool(x["early"]) for x in records),sum(x["delta"]>0 for x in records),
              sum(x["delta"]<0 for x in records),round(sum(x["delta"] for x in records),2))
