"""H13. Изолированный архив минут TQBR для исполнения и отдельный декабрьский срез."""

from contextlib import closing
from itertools import groupby
import sys

from market_data.m5_iss import Archive, candles
from market_data.snapshots import digest, readonly
from research.exit_data import minute
from research.exit_scale import original
from research.pulse_config import read
from research.pulse_intraday import read_db
from research.pulse_release import STUDY
from research.pulse_sources import local
from research.rotation_mix import inputs
from trend_models.pulse import check_bar

from research.replay_config import HOME,LATEST,check


def hourly(rows):
    def compress(tag, ticks):
        return [tag+":00",ticks[0][1],max(r[2] for r in ticks),min(r[3] for r in ticks),sum(r[4] for r in ticks)]
    return [compress(tag,list(ticks)) for tag,ticks in groupby(rows,lambda r:r[0][:2])]


def remote(archive,s,d,hours):
    return original(s,d,minute(archive,s,d,hours[0][0],hours[-1][0][:2]+":59"))


def prefetch(older=False):
    check()
    a = Archive(HOME/"iss")
    paths = local()
    b,m,items = inputs()
    window = "all" if older else "C"
    dates = b["dates"][window]
    need = {(c["symbol"],c["start"]) for c in items if c["owner"]!="sweep"
            and c["day"]>=dates[0] and c["end"]<=dates[-1]}
    for k,group in read("study",STUDY)["details"].items():
        if k.startswith(window+"/") and k.endswith("/base"):
            need.update((t["symbol"],t["exit"][:10]) for t in group["trades"])
    for s in sorted(s for s,stream in m.tape.items() if stream.get(dates[-1],{}).get("member")):
        candles(a.get,s,24,LATEST[0],LATEST[-1])
    print("Свежие данные",len(a.requests),flush=True)
    targets = sorted((s,d) for s,d in need if s not in paths and (not older or d<"2024"))
    for i,(s,d) in enumerate(targets):
        hours = m.tape[s][d]["bars"]
        if hours and hourly(remote(a,s,d,hours))!=hours:
            raise ValueError((s,d))
        if i%50==0:
            print(i,len(targets),s,d,len(a.requests),flush=True)
    print("Готово",len(a.requests),flush=True)


class Minutes:
    """Минуты выдаются только при полной сверке с исходными часами исполнения."""

    def __init__(self,market,fetch=False):
        self.market = market
        self.paths = local()
        self.cache = {}
        self.log = {}
        self.remote = Archive(HOME/"iss",offline=not fetch)

    def get(self,s,d):
        if (s,d) in self.cache:
            return self.cache[s,d]
        hours = self.market.tape[s][d]["bars"]
        if not hours:
            raise ValueError(f"Нет часов {s} {d}")
        name = {("MAIL","2021-12-14"):"VKCO",("TCSG","2024-11-28"):"T"}.get((s,d),s)
        source = "ISS"
        bars = []
        if name in self.paths:
            with closing(readonly(self.paths[name])) as db:
                ticks = [r for r in read_db(db,"1M",d,d) if hours[0][0]<=r[0][11:16]<=hours[-1][0][:2]+":59"]
            if all(check_bar(r) and r[0][16:]==":00" for r in ticks):
                bars = original(name,d,[(ts[11:16],o,h,l,int(v)) for ts,o,h,l,_,v in ticks])
                source = "SQLite"
        if not bars or hourly(bars)!=hours:
            source = "ISS"
            bars = remote(self.remote,name,d,hours)
        if (hourly(bars)!=hours or any(a[0]>=b[0] for a,b in zip(bars,bars[1:]))):
            raise ValueError(f"Минуты не согласованы с часами {s} {d}")
        self.log[s,d] = dict(symbol=s,source_code=name,day=d,source=source,minutes=len(bars),
                             first=bars[0][0],last=bars[-1][0],hours=len(hours),proof=digest(bars))
        self.cache[s,d] = bars
        return bars

    def fresh(self):
        result = []
        for s,tape in sorted(self.market.tape.items()):
            if not tape.get("2026-12-25",{}).get("member"):
                continue
            quotes = candles(self.remote.get,s,24,LATEST[0],LATEST[-1])
            seen = set()
            for ts,r in quotes.items():
                d = ts[:10]
                if d not in LATEST or d in seen or not check_bar((ts,r["open"],r["high"],r["low"],r["close"],r["volume"])):
                    raise ValueError("Неверная свеча "+s+ts)
                seen.add(d)
                result.append(dict(symbol=s,day=d,**{k:r[k] for k in ("open","high","low","close","volume","value")}))
            for d in LATEST:
                if d not in seen:
                    result.append(dict(symbol=s,day=d,open=None,high=None,low=None,close=None,volume=None))
        return result


if __name__=="__main__" and "--fetch" in sys.argv:
    prefetch("--older" in sys.argv)
