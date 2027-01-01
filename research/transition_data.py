"""H11. Разделение информации в день сигнала, на второй день и на проверочном горизонте."""
from collections import Counter, defaultdict
from statistics import fmean
import sys

from research.exit_data import inputs as panel
from research.exit_rights import events
from research.management_data import inputs as indices
from research.rotation_data import order, segments
from research.rotation_mix import inputs
from research.rotation_study import read as h10, PIVOTS
from research.short_plan import source
from research.transition_config import read, store
from research.trend_review import relative, select, observe, summary
from risk.shorts import allowed
from trend_models.price_action import candles, patterns, REVERSALS
from trend_models.transition import (aligned, boundary, distance_bases, held, milestone,
                                     state_rows, strength, votes)

FRAMES_KEY = "6f92f702dac001aa87d902ca5d6ba9e5913215b9c342cf3f8c4bd850430db5ad"


def later(m, raw, index, ex, s, days, i, e, c):
    """Признаки и условия заново на t+2. Финальную дату исходной идеи не передвигаем."""
    if i+3 >= len(days):
        return None, "Разрыв"
    t = i+2
    day, start = days[t], days[t+1]
    stream = m.tape[s]
    if not all(stream[d]["member"] for d in days[i+1:t+2]):
        return None, "Состав"
    if not stream[start]["terms"] or any(not index.get(d) for d in days[t-60:t+1]):
        return None, "Условия"
    if any(d in ex[s] for d in days[i+1:t+1]):
        return None, "Отсечка"
    side = e["side"]
    if side < 0 and not allowed(start,"10:00"):
        return None, "Запрет"
    key = "low" if side > 0 else "high"
    if any(side*(stream[d][key]-c["invalidation"]) <= 0 for d in days[i+1:t+1]):
        return None, "Защита нарушена"
    q = order(m, raw, index, s, days[t-60:t+1], dict(e,kind="wait"), original_end=c["end"])
    if any(side*(stream[d][key]-q["invalidation"]) <= 0 for d in days[i+1:t+1]):
        return None, "Шаг изменился"
    q.update(through=c["through"], source_id=e["id"], origin_day=e["day"])
    return q, "Доступно"


def inspect_return(e, rows, states, days, i, vol, num):
    """Отложенные исходы хранятся вне списка заявок."""
    b, side, level = num[e["breach"]], e["side"], e["ref"]
    wall = boundary(states[b]["raw"], num[e["ref_day"]], side)
    ahead = [(days[j],float(rows[j].close)) for j in range(i,min(len(rows),i+41))]
    check = days[i+2] if i+2 < len(days) else None
    result = (held([c for _, c in ahead[1:3]],level,side) if check else None)
    warning = next((days[j] for j in range(b,i+1) if states[j]["warning"]==side), None)
    short, atr = distance_bases(rows,b)
    depth = side*(level-e["extreme"])
    outside = all((float(rows[j].open)-level)*side < 0 and
                  (float(rows[j].close)-level)*side < 0 for j in range(b+1,i))
    return dict(id=e["id"], symbol=e["symbol"], side=side, level=level, ref_day=e["ref_day"],
                known=e["known"], breach=days[b], warning=warning, day=days[i], lag=i-b+1,
                pa=e["pa"], outside=outside, approach=fmean(vol[b-3:b]), breach_vol=vol[b],
                return_vol=vol[i], extreme=e["extreme"], outer=wall, check=check, held=result,
                short_range=short, atr14=atr, depth=depth,
                short_depth=depth/short if short else None, atr_depth=depth/atr if atr else None,
                outer_held=milestone(ahead,wall,side,2) if wall else None,
                first_change=next((x["day"] for x in states[i+1:i+41] if x["d1"]==side),None),
                through=ahead[-1][0])


def card(c, state, row, vol, pa, levels):
    side = c["side"]
    x = {k:v for k,v in state.items() if k not in ("point","raw")}
    yes, no = votes(x,side)
    span = float(row.high-row.low)
    return dict(x, id=c["id"], symbol=c["symbol"], owner=c["owner"], kind=c.get("kind","h9"),
                side=side, yes=yes, no=no, aligned=aligned(x,side), pa=pa,
                group=levels, volume=vol, close=float(row.close), location=strength(row,side),
                span=span, body=float(row.close-row.open)*side,
                effort=side*float(row.close-row.open)/span/vol if span and vol else None,
                upper=float(row.high-max(row.close,row.open)), lower=float(min(row.open,row.close)-row.low),
                rs=c["x"].get("rs"), tick=c["tick"])


def run(verify=False):
    packet = read("frames", FRAMES_KEY)
    x = h10("pivots", PIVOTS)
    _, m, original = inputs()
    raw, index = panel(), indices()["index"]
    ex = events(raw, source()[2])[2]
    wanted = defaultdict(list)
    records = {r["id"]:r for r in x["records"]}
    items = original+x["items"]
    for c in items:
        wanted[c["symbol"], c["day"]].append(c)
    sample = {q["id"] for q in select(x["records"], m.number)}
    cards, waits, returns, tests, observations = {}, [], [], [], []
    timeline, coverage = [], Counter()
    for s, stream in sorted(m.tape.items()):
        series = raw["series"][s]
        for days in segments(stream,m.calendar,raw["segments"][s]):
            num = {d:i for i,d in enumerate(days)}
            rows = candles((d,*(stream[d][k] for k in ("open","high","low","close"))) for d in days)
            states = list(state_rows(rows))
            trends = [v["d1"] or 0 for v in states]
            vol = [relative(series, days, i) if i>=20 else None for i in range(len(days))]
            for i, day in enumerate(days):
                state = states[i]
                state.update(packet["data"][s][day])
                ps = state["point"]
                coverage["days"] += 1
                for k in ("d1","w1","h8","h4"):
                    coverage[k] += int(state[k] is not None)
                if day >= "2026-01-01" or (s,day) in wanted:
                    bar = rows[i]
                    marks = [p for p in patterns(rows,i) if p.code in (*REVERSALS,"force")]
                    timeline.append(dict(symbol=s, high=float(bar.high), low=float(bar.low),
                        close=float(bar.close), open=float(bar.open), volume=series[day][4], relative=vol[i],
                        center=days[ps.index] if ps else None, value=ps.value if ps else None,
                        pa=" ".join(("+" if q.side>0 else "-")+q.code for q in marks),
                        **{k:v for k,v in state.items() if k not in ("raw","point","floor","ceiling")}))
                for c in wanted[s,day]:
                    key = c["id"]
                    e = records.get(key)
                    if e and (e["trend"] != trends[i] or c["x"]["relative"] != round(vol[i],9)):
                        raise ValueError("Расхождение с H10 "+key)
                    pa = e["pa"] if e else x["tags"][key]["pa"]
                    cards[key] = card(c,state,rows[i],vol[i],pa,e["lag"] if e else None)
                    if not e:
                        continue
                    if e["kind"] == "return":
                        info = inspect_return(e,rows,states,days,i,vol,num)
                        new, info["eligibility"] = later(m,raw,index,ex,s,days,i,e,c)
                        returns.append(info)
                        if new:
                            new["held"] = info["held"]
                            waits.append(new)
                            # Полный пересчёт на дате решения. PA принадлежит исходному возврату.
                            future = dict(states[i+2], **packet["data"][s][days[i+2]])
                            cards[new["id"]] = card(new,future,rows[i+2],vol[i+2],e["pa"],e["lag"])
                        if key in sample:
                            # Цены H10 в историческом номинале, число акций из панели.
                            subset = {d:[0,0,0,stream[d]["close"],series[d][4]] for d in days[i-20:i+3]}
                            obs = observe(e,days,subset,trends,i)
                            if obs:
                                observations.append(dict(obs,id=key))
                    elif e["kind"] == "test":
                        tests.append(dict(id=key,symbol=s,side=e["side"],day=day,source=e["source"],
                            test_pa=pa,source_pa=e["source_pa"],ref=e["ref"],extreme=e["extreme"],
                            test_vol=vol[i],return_vol=vol[num[e["source"]]],lag=e["lag"]))
    if len(cards) != len(items)+len(waits) or len(returns) != 2012 or len(tests) != 776:
        raise ValueError(("Неполные карточки",len(cards),len(items),len(waits),len(returns),len(tests)))
    counts = summary(observations)
    if counts["all"]["total"] != dict(n=819,turn=142,mixed=276):
        raise ValueError("Изменились контрольные наблюдения")
    print(coverage, len(cards), Counter(q["eligibility"] for q in returns), flush=True)
    store("signals", dict(cards=cards, waits=waits, returns=returns, tests=tests, sample=observations,
          counts=counts, coverage=dict(coverage), timeline=timeline, frames=FRAMES_KEY, source=PIVOTS), verify)


if __name__ == "__main__":
    run("--verify" in sys.argv)
