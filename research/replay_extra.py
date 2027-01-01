"""Дополнительная проверка после основной серии. Срок действия входа и резерв 15М."""
import json
import sys
import zlib

from backtesting.replay_minutes import Tape
from market_data.snapshots import digest, encode
from research.pulse_config import read as h12
from research.pulse_release import VOLUME
from research.replay_check import summary
from research.replay_plans import inside,setup
from research.replay_sources import HOME,Minutes,check
from research.rotation_mix import FEES,inputs
from research.rotation_study import PIVOTS,read as h10
from research.rotation_tape import tapes
from research.transition_config import read as h11
from research.transition_study import SIGNALS

from research.replay_release import PRIMARY


def load(name,key):
    check()
    data = json.loads(zlib.decompress((HOME/(name+".z")).read_bytes()))
    if digest(data)!=key:
        raise ValueError("Изменён срез H13 "+name)
    return data


def run(verify=False,fetch=False):
    if verify and fetch:
        raise ValueError("Проверка без сети")
    old = load("study",PRIMARY)
    b,m,items = inputs()
    x = h10("pivots",PIVOTS)
    if tapes(m)[1]!=x["links"] or b["dates"]["all"]!=old["dates"]["all"]:
        raise ValueError("Другая панель")
    pool,_ = setup(items,x,h11("signals",SIGNALS),h12("intraday",VOLUME))
    pool["noPL15"] = pool["noPL"]+pool["volume"]
    source = Minutes(m,fetch)
    cache,results,trades,checked = {},[],[],[]
    for p in ("C","all","2022"):
        days = b["dates"][p]
        for f in FEES:
            for k in ("base","noPL","add15","noPL15"):
                for window in (1,5,15):
                    tape = Tape(m,source,cache=cache,window=window)
                    a = tape.run([c for c in pool[k] if inside(c,days)],days,f,k.endswith("15"))
                    metrics = summary(tape,a)
                    key = "/".join((p,f,"both","mm",k))
                    if window==1 and k!="noPL15":
                        if metrics!=old["scores"][key]:
                            raise ValueError("Основная серия отличается "+key)
                        checked.append(key)
                    count = sum(t["entry"][11:]>"11:00" and t["owner"]!="sweep" for t in a["trades"])
                    results.append(dict(period=p,tariff=f,model=k,window=window,late=count,**metrics))
                    trades.extend(dict(account=key,window=window,**t) for t in a["trades"])
            print(p,f,len(results),len(source.log),flush=True)
    packet = dict(previous=PRIMARY,checks=checked,rows=results,trades=trades,
                  sessions=[source.log[k] for k in sorted(source.log)],requests=source.remote.requests)
    raw = encode(packet)
    dest = HOME/"extra.z"
    if not verify:
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(zlib.compress(raw,4))
        temp.replace(dest)
    if zlib.decompress(dest.read_bytes())!=raw:
        raise ValueError("Отличается результат проверки")
    print(digest(packet),len(raw),flush=True)


if __name__=="__main__":
    run("--verify" in sys.argv,"--fetch" in sys.argv)
