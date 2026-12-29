"""Сборка локального выпуска H2 из сверенных расчётов."""
from collections import defaultdict
import hashlib
import json
import sys
import zlib

from backtesting.exit_rules import RULES
from market_data.m5_iss import THROUGH
from market_data.snapshots import digest,encode
from research import exit_range,exit_report,exit_fixed,exit_forward,exit_rights
from research.exit_data import HOME,inputs
from research.exit_study import VERSION,PROTOCOL,grid,file
from research.m1 import save,csv_bytes
from research.pa_moex_publish import trades
from web.routers.exits import RELEASE,FILES,render

FIXED="8298e79b2414adeef6f57c9fb8d89b6ca13bf8c719a5a6fbe4e2c073e422b8c4"
WIDE_MOVES="a7b02a612b5f9a376bac8a097ce12988421c981e43037ed84711b920c9439f08"
COLUMNS="source symbol side start end entry exit high low best best_at move mfe mae upper back capture quantity net reason model partial initial gross peak_cash fees borrow rights".split()


def fixed_stats(values):
    return dict(count=len(values),early=sum(bool(v["early"]) for v in values),
                better=sum(v["delta"]>0 for v in values),worse=sum(v["delta"]<0 for v in values),
                delta=round(sum(v["delta"] for v in values),2))


def export(root,results,broad,folder):
    prices=inputs()["series"]
    def statements():
        for t in grid():
            if t.case=="base":
                raw=json.loads(zlib.decompress(file(root,t).read_bytes()))
                if digest(raw)!=results[t.key]["proof"]:
                    raise ValueError("Не совпал журнал счёта")
                yield t.key,raw["days"]
        for k,v in broad.items():
            yield k,exit_range.load(folder,k,v)
    for key,days in statements():
        if results.get(key,{}).get("open_positions"):
            end=days[-1]["day"]
            for x in trades(key,days,{s:v[end][3] for s,v in prices.items() if end in v}):
                if x["remaining"]:
                    yield "open.csv",dict(key=key,source=x["source"],qty=x["remaining"],
                                           mark=float(x["marked"]),net=float(x["pnl"]))
        for d in days:
            yield "equity.csv",dict(key=key,**{x:float(d[x]) for x in (
                "equity","long_net","short_net","monthly","carry","fees","dividends","compensation")},day=d["day"])
            for e in d["events"]:
                if e["kind"] in ("entry","exit"):
                    yield "fills.csv",dict(key=key,day=d["day"],**{x:e[x] for x in (
                        "source","kind","time","symbol","side","price","quantity","reason","fee","stop","volume")})
                if e["kind"]=="order" and key in broad:
                    yield "wide_orders.csv",dict(key=key,day=d["day"],**{x:e[x] for x in (
                        "source","symbol","side","qty","reason","stop")})


def generate():
    moves=exit_fixed.load()
    fixed=json.loads((HOME/"fixed.json").read_bytes())
    folder,wide=exit_range.read()
    detail=json.loads(zlib.decompress((HOME/"wide_moves.z").read_bytes()))
    if digest(detail)!=WIDE_MOVES or digest(fixed)!=FIXED or wide["conflicts"]:
        raise ValueError("Не подтверждены дополнительные проверки")
    primary,_=exit_report.read()
    results=moves["results"]
    broad=wide["results"]
    tables=defaultdict(list)
    tables["fixed.csv"]=fixed
    tables["matches.csv"]=moves["matches"]
    tables["open.csv"]=list(detail["open"])
    tables["management.csv"]=moves["logs"]
    tables["accounts.csv"]=list(results.values())
    tables["regimes.csv"]=[dict(day=k,mode=v) for k,v in moves["regimes"].items()]
    tables["wide.csv"]=list(broad.values())
    tables["terms.csv"]=wide["terms"]
    tables["scale.csv"]=wide["scale"]
    tables["exclusions.csv"]=[dict(symbol=s,day=d) for s,d in wide["issues"]]
    tables["rights.csv"]=[dict(x,issuer=exit_rights.CONFIRMED.get((x["symbol"],x["record"]),(None,None))[1])
                          for x in wide["payments"]]
    tables["availability.csv"]=[dict(symbol=s,**q) for s,q in wide["calendars"].items()]
    records={**moves["records"],**detail["records"]}
    for k,items in records.items():
        for x in items:
            tables["trades.csv"].append({field:v for field,v in x.items() if field!="parts"})
            for y in x["parts"]:
                item=dict(key=k,source=x["source"],side=x["side"],**y)
                item["entry_price"]=item.pop("buy")
                item["exit_price"]=item.pop("sell")
                tables["parts.csv"].append(item)
    for name,row in export(primary,results,broad,folder):
        tables[name].append(row)
    unclosed=tables["open.csv"]
    for key,items in records.items():
        account=(results if key in results else broad)[key]
        held=[t for t in unclosed if t["key"]==key]
        total=100000+sum(r["net"] for r in items+held)-account["monthly"]
        if len(items)+len(held)!=account["buys"]+account["opened"] or abs(total-account["final"])>.005:
            raise ValueError("Остаток и закрытые сделки не сходятся со счётом "+key)
    if set(tables)!=set(FILES):
        raise ValueError("Список выгрузок")
    sizes={name:len(items) for name,items in tables.items()}
    for name in list(tables):
        items=tables.pop(name)
        fields=sorted(set().union(*(set(x) for x in items))) if name in ("accounts.csv","management.csv") else None
        tables[name]=csv_bytes([{field:x.get(field) for field in fields} for x in items] if fields else items)
    report=dict(version=VERSION,protocol=PROTOCOL,primary=exit_report.PRIMARY,wide_proof=exit_range.WIDE,
        through=THROUGH,admission=False,labels=list(RULES.items()),curves=moves["curves"],timeline=moves["timeline"],
        passed=moves["passed"],checks=moves["checks"],results=results,wide=broad,stats={**moves["stats"],**detail["stats"]},
        cols=COLUMNS,data={k:[[x[col] for col in COLUMNS] for x in rows] for k,rows in records.items()},
        fixed={fee:fixed_stats([x for x in fixed if x["tariff"]==fee]) for fee in ("investor","trader")},
        fixedRows={x["tariff"]+"/"+x["source"]:x for x in fixed},
        forward=exit_forward.status(),open=unclosed,sizes=sizes,
        files={k:hashlib.sha256(v).hexdigest() for k,v in tables.items()})
    return report,tables


def publish():
    report,tables=generate()
    folder=RELEASE/digest(report)
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"report.json",encode(report))
    for name,raw in tables.items():
        save(folder/name,raw)
    marker=RELEASE/("published-"+folder.name)
    save(marker,folder.name.encode())
    marker.replace(RELEASE/"published")
    print(folder.name,report["sizes"],flush=True)
    return folder


def offline(folder):
    report=json.loads((folder/"report.json").read_bytes())
    if digest(report)!=folder.name:
        raise ValueError("Контрольная сумма")
    html=render(report,offline=True)
    path=folder/digest(html)
    path.mkdir(exist_ok=True)
    save(path/"index.html",html.encode())
    print(path/"index.html")


if __name__=="__main__":
    target=RELEASE/(RELEASE/"published").read_text() if "--offline" in sys.argv else publish()
    if "--tables" not in sys.argv:
        offline(target)
