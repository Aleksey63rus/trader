"""H11. Проверки перед показом результатов, разбор равных входов."""
from collections import Counter, defaultdict
from statistics import fmean, median

from backtesting.transition import captured
from trend_models.transition import aligned
from research.transition_config import read

STUDY = "2f57543976bc7d195efc502aab10559ecd6902e3f17a5dd0ca663a5a176926cb"
MINUTES = "5ba56f8425966a20e316bb109a04336bfed3968147d59faabb058fd3c17c8c84"


def matched(rows):
    control = {(r["period"],r["fee"],r["id"]):r for r in rows if r["model"]=="base"}
    groups = defaultdict(list)
    counts = Counter()
    for q in rows:
        key = q["period"],q["fee"],q["id"]
        ref = control[key]
        if any(ref[k]!=q[k] for k in ("price","qty","entry","side","risk","sl")):
            raise ValueError("Сдвиг исходного входа")
        counts[key] += 1
        delta = q["net"]-ref["net"]
        for group in ("both","long" if q["side"]==1 else "short",q["owner"]):
            groups[q["period"],q["fee"],q["model"],group].append((q,delta))
    if set(counts.values())!={9}:
        raise ValueError("Не все варианты сопровождения")
    result = []
    for (period,fee,model,group), items in sorted(groups.items()):
        positions,values = zip(*items)
        result.append(dict(period=period,fee=fee,model=model,group=group,n=len(items),
            changed=sum(v!=0 for v in values),better=sum(v>0 for v in values),
            worse=sum(v<0 for v in values),mean_delta=round(fmean(values),4),
            median_delta=round(median(values),4),net=round(sum(r["net"] for r in positions),2),
            delta=round(sum(values),2),moves=sum(r["steps"] for r in positions),**captured(positions)))
    return result


def decision(study):
    scores = study["scores"]
    verdict = []
    for p in ("C","all"):
        for fee in ("investor","trader"):
            for other in ("base","control"):
                base = scores[f"{p}/{fee}/both/{other}"]
                new = scores[f"{p}/{fee}/both/main"]
                verdict.append(dict(period=p,fee=fee,reference=other,
                    profit=round(new["pct"]-base["pct"],5), draw=round(new["dd"]-base["dd"],5),
                    passed=new["pct"]>base["pct"] and new["dd"]<=base["dd"]))
    return verdict


def verify(study,signals,minutes):
    groups = defaultdict(list)
    for row in study["groups"]:
        groups[row["account"]].append(row)
    for account, q in study["scores"].items():
        p, _, side, model = account.split("/")
        group = groups[account]
        if (sum(g["n"] for g in group)!=q["n"] or q["buyers"]+q["sellers"]!=q["n"]
                or side=="long" and q["sellers"] or side=="short" and q["buyers"]
                or abs(q["long_net"]+q["short_net"]-q["monthly"]+100000-q["nav"])>.021):
            raise ValueError("Сверка сторон "+account)
        if account not in study["details"]:
            continue
        trades = {r["id"]:r for r in study["details"][account]["trades"]}
        curve = study["curves"][account]
        if len(trades)!=q["n"] or len(curve)!=len(study["dates"][p]) or curve[-1]!=q["nav"]:
            raise ValueError("Неполная детализация")
        for t in trades.values():
            if model=="main" and t["frame"]!=8:
                raise ValueError("Период сопровождения")
        if model in ("main","gate4","gate8","gate24"):
            for r in study["details"][account]["changes"]:
                if r["active"]!=trades[r["id"]]["entry"] and not (
                    r["extension"] and r["known"]<=r["extension"]<r["active"]):
                    raise ValueError("Не подтвержден перенос")
    cards = signals["cards"]
    tests = {q["id"]:q for q in signals["returns"]}
    for q in signals["waits"]:
        source = tests[q["source_id"]]
        if (q["day"]!=source["check"] or q["held"]!=source["held"]
                or not source["day"]<q["day"]<q["start"]<=q["end"]):
            raise ValueError("Преждевременное удержание")
    for a in cards.values():
        if (aligned(a,a["side"])!=a["aligned"] or any((a[k] or "")[:10]>a["day"]
                for k in ("week","time4","time8"))):
            raise ValueError("Будущее в признаках")
    if any(q["remaining"] for q in minutes["log"]):
        raise ValueError("Минуты не подтверждены")
    ozon = tests["OZON/2026-09-03/return"]
    if ((ozon["outer"],ozon["warning"],ozon["check"],ozon["first_change"],ozon["outer_held"])
            !=(3325,"2026-08-31","2026-09-07","2026-09-29","2026-10-14")):
        raise ValueError("Хронология OZON")
    return decision(study),matched(study["pairs"])


if __name__=="__main__":
    a = read("study",STUDY)
    verdict, pairs = verify(a,read("signals",a["source"]),read("minutes",MINUTES))
    print(len(a["verified"]), len(pairs), sum(t["passed"] for t in verdict))
    for q in pairs:
        if q["fee"]=="investor" and q["group"]=="both":
            print(q["period"],q["model"],q["n"],q["changed"],q["better"],q["worse"],
                  q["delta"],q["avg_r"],q["capture"])
