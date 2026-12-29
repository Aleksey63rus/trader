"""H3. Часы TQBR для проверки на меняющемся составе без записи в базу графиков."""
from datetime import date, timedelta
from market_data.m5_iss import Archive, candles, THROUGH
from market_data.snapshots import ROOT
from research.exit_data import inputs

HOME = ROOT / "data/research/fractal_20261229"


def windows(data):
    for symbol in sorted(data["series"]):
        months = [m for m, group in sorted(data["months"].items()) if symbol in group["weights"]]
        first = date.fromisoformat(months[0] + "-01") - timedelta(days=65)
        end = date.fromisoformat(months[-1] + "-01") + timedelta(days=92)
        yield symbol, first.isoformat(), min(end.isoformat(), THROUGH)


def download():
    a = Archive(HOME / "iss")
    for s, start, end in windows(inputs()):
        bars = candles(a.get, s, 60, start, end)
        print(s, start, end, len(bars), len(a.requests), flush=True)


if __name__ == "__main__":
    download()
