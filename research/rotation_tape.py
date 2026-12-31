"""H10. Дополнение часов для смены тикера и отдельная проверка OZON по минутам."""
from market_data.m5_iss import Archive,candles,valid
from market_data.snapshots import digest
from research.fractal_hours import times
from research.rotation_mix import HOME
from backtesting.adapt import MAIN,queue
from backtesting.structure import execute,path

REQUESTS = (("OZON","2026-09-14",1),("VKCO","2021-12-14",60),("OZON","2026-09-04",1))


def tapes(m,fetch=False):
    archive = Archive(HOME/"iss",offline=not fetch)
    result = {}
    for s,d,size in REQUESTS:
        raw = list(candles(archive.get,s,size,d,d).values())
        source = m.tape[s][d]
        prices = [raw[0]["open"],max(x["high"] for x in raw),min(x["low"] for x in raw),raw[-1]["close"]]
        if (not all(valid(r) for r in raw) or prices!=[source[k] for k in ("open","high","low","close")]
                or any(a["begin"]>=b["begin"] for a,b in zip(raw,raw[1:]))):
            raise ValueError("Несовпадение дневной свечи "+s+d)
        lo,hi = times(d)
        result[d] = [[x["begin"][11:16],x["open"],x["high"],x["low"],int(x["volume"])]
                     for x in raw if lo<=x["begin"][11:16]<hi]
    # Закрываем под новым кодом в день смены, новых входов по этим строкам нет.
    for old,new,d in (("MAIL","VKCO","2021-12-14"),("TCSG","T","2024-11-28")):
        prev = m.calendar[m.number[d]-1]
        r = m.tape[new][d]
        prior = m.tape[old][prev]
        if d in m.tape[old] or r["rights"] or not .75<r["close"]/prior["close"]<1.25:
            raise ValueError("Переход тикера "+old)
        m.tape[old][d] = dict(r,member=False,factor=prior["factor"],bars=result.get(d,r["bars"]))
    return result,digest([q["url"] for q in archive.requests])


def minute(m,c,bars):
    """Два коридора цены на одном событии. В портфели этот опыт не входит."""
    o,b,_ = queue(m,[c],{},MAIN,100000,100000,0)[0]
    side = c["side"]
    if side!=1:
        raise ValueError("Проверяется покупка OZON")
    j = next(j for j,a in enumerate(bars) if a[2]>=b["trigger"])
    example = dict(id=c["id"],day=c["start"],trigger=b["trigger"],sl=b["sl"],touch=bars[j][0],
        next=bars[j+1][0],opening=bars[j+1][1],high=bars[j+1][2],low=bars[j+1][3],upper=b["hi"])
    for label,lower in (("strict",b["lo"]),("symmetric",b["trigger"]*.99)):
        if not b["n"]:
            example[label] = dict(status=b["why"])
            continue
        trade,reason,hit = execute(o,dict(b,lo=lower),bars,"investor")
        r = example[label] = dict(status=reason,hour=hit)
        if not trade:
            continue
        d = c["start"]
        stream = dict(m.tape[c["symbol"]])
        stream[d] = dict(stream[d],bars=bars)
        dates = m.calendar[m.number[d]:m.number[c["end"]]+1]
        v = path(trade,dates,stream,"investor",24)
        r.update(entry=trade["tag"],price=trade["px"],qty=trade["quantity"],exit_price=v["price"],
                 **{k:v[k] for k in ("net","r","reason","exit","changes","mfe","fee","rights")})
    return example
