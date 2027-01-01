"""H13. Проверка дневных кандидатов после среза, без симуляции незрелых сделок."""
from collections import defaultdict

from market_data.sources import rows
from research.adaptive_data import label
from research.exit_data import inputs
from research.exit_rights import events
from research.fractal_signals import decisions
from research.horizon_data import observe
from research.management_data import ROUTE
from research.replay_sources import LATEST
from research.short_plan import source


def recent(minutes):
    quotes = minutes.fresh()
    past = inputs()
    if past["dates"][-1]!="2026-12-25":
        raise ValueError("Изменился конец панели")
    symbols = set(past["months"]["2026-12"]["weights"])
    if {(r["symbol"],r["day"]) for r in quotes}!={(s,d) for s in symbols for d in LATEST}:
        raise ValueError("Изменился декабрьский состав")
    index = dict(zip(past["dates"],past["benchmark"],strict=True))
    tail = rows(minutes.remote.get(ROUTE,interval=24,start=0,
                **{"from":LATEST[0],"till":LATEST[-1]}),"candles")
    if tuple(r["begin"][:10] for r in tail)!=LATEST or min(r["close"] for r in tail)<=0:
        raise ValueError("Даты индекса")
    index.update({r["begin"][:10]:r["close"] for r in tail})
    history = past["dates"][-180:]
    dates = history+list(LATEST)
    known = events(past,source()[2])[2]
    series,segments,panel = {},{},defaultdict(dict)
    for s in sorted(symbols):
        data = {d:past["series"][s][d] for d in history if d in past["series"][s]}
        data.update({r["day"]:[r[k] for k in ("open","high","low","close","volume","value")]
                     for r in quotes if r["symbol"]==s and r["close"]})
        series[s] = data
        borders = {d for d in history if past["segments"][s].get(d)==d}
        _,segments[s] = observe(s,data,dates,past["months"],[index[d] for d in dates],borders,panel)
    def eligible(s,d):
        return d in LATEST and panel[d].get(s,{}).get("member",False)
    plans = decisions(series,segments,dates,index,known,eligible)
    for r in quotes:
        s,d = r["symbol"],r["day"]
        result = label(plans.get(d,{}).get(s,{})) if eligible(s,d) else None
        side,owner = result or (0,"")
        r.update(imoex=index[d],eligible=eligible(s,d),owner=owner,side=side,base=bool(side),
                 noPL=bool(side) and (owner,side)!=("pa_turn",1),
                 sessions=len(LATEST)-LATEST.index(d)-1,status="Наблюдение" if side else "")
    return quotes
