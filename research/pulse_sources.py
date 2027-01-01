"""H12. Отдельный снимок ISS для бумаг без локальных минут."""
from contextlib import closing
import sys

from market_data.m5_iss import Archive, candles
from market_data.snapshots import ROOT, readonly
from research.exit_data import inputs
from research.pulse_config import HOME, check
from research.transition_config import read
from research.transition_study import SIGNALS


def local():
    result = {}
    for path in sorted((ROOT/"data/markets").glob("*.sqlite")):
        with closing(readonly(path)) as db:
            header = dict(db.execute("SELECT key,value FROM meta"))
            if header.get("board") != "TQBR":
                continue
            if header["ticker"] != path.stem:
                raise ValueError("Код базы " + path.name)
            result[path.stem] = path
    return result


def selection(data, history, paths):
    dates = data["dates"]
    for s in sorted(set(data["series"]) - paths.keys()):
        sample = [q for q in history["returns"] if q["symbol"] == s]
        if not sample:
            sample = [q for q in history["cards"].values() if q["symbol"] == s]
        if not sample:
            # Без плана проверяем только наличие исходных минут в последнем месяце состава.
            d = next(d for d in reversed(dates) if d in data["series"][s]
                     and s in data["months"].get(d[:7],{}).get("weights",{}))
            sample = [dict(day=d,id=s+"/"+d+"/coverage")]
        last = max(sample, key=lambda q: q["day"])
        i = dates.index(last["day"])
        if i < 20:
            raise ValueError("Короткая история")
        yield s, dates[i-20], dates[i], last["id"]


def download(fetch=False, execution=False):
    check()
    archive = Archive(HOME/"iss", offline=not fetch)
    data = inputs()
    for s, start, end, uid in selection(data, read("signals",SIGNALS), local()):
        if execution:
            if not uid.endswith("/return"):
                continue
            start = end = data["dates"][data["dates"].index(end)+1]
        bars = candles(archive.get, s, 1, start, end)
        print(s, start, end, uid, len(bars), len(archive.requests), flush=True)


if __name__ == "__main__":
    download("--fetch" in sys.argv, "--execution" in sys.argv)
