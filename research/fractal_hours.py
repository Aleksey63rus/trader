"""Разбор сохранённых страниц ISS. Расписание для исполнения отделено от графика."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import groupby

from market_data.m5_iss import Archive, candles, valid
from market_data.m5_terms import conditions
from market_data.moex_hours import hours
from market_data.snapshots import digest
from research.exit_data import HOME as H2, infer, inputs, NAMES
from research.exit_scale import scale, price, factor
from research.fractal_data import HOME, windows
from research.fractal_study import frames
from research.pa_hours import COLS, roll
from trend_models.fractal_stop import organize


@lru_cache(maxsize=4096)
def times(d):
    h = hours(d, primary=True)
    # Исключаем часы, пересекающие конец торгового периода или особое открытие.
    return h.start, h.end[:2]+":00"


def checked(raw, symbol, day, daily):
    result = []
    k = factor(symbol, day)
    for stamp, b in raw:
        if (not valid(b) or b["volume"] != int(b["volume"]) or stamp[13:] != ":00:00"
                or b["end"][:13] != stamp[:13] or result and result[-1][0] >= stamp):
            raise ValueError("Неверный бар "+symbol+stamp)
        fields = [b[k] for k in COLS]
        if k != 1:
            fields[:4] = [float(price(x,k)) for x in fields[:4]]
        result.append([stamp,*fields])
    if not daily:
        return result, "вне дневного ряда"
    def match(rows):
        total = roll(rows)
        return all(abs(a-b)<1e-7 for a,b in zip(total,daily[:5],strict=True))
    if match(result):
        return result, None
    if day == "2025-04-10":
        before = [r for r in result if r[0][11:16] < "19:00"]
        if before and match(before):
            return before, "до вечера"
    if any(abs(x-y)>=1e-7 for x,y in zip(roll(result)[:4],daily[:4],strict=True)):
        raise ValueError("Часовые цены расходятся с днём "+symbol+day)
    return result, "только объём"


class HoursTape:
    def __init__(self, data):
        self.bars, self.levels, self.terms, self.volumes = {}, {}, {}, {}
        archive = Archive(HOME/"iss", offline=True)
        self.issues = []
        self.audit = []
        for s, start, end in windows(data):
            raw = candles(archive.get, s, 60, start, end)
            self.process(data, s, start, end, raw)
        self.pages = len(archive.requests)
        self.proof = digest(archive.requests)

    def process(self, data, s, start, end, raw):
        daily = data["series"][s]
        main = [d for d in data["dates"] if start<=d<=end]
        calendar = set(main)
        sequence = []
        days = set()
        prev = deque(maxlen=64)
        volume = 0
        for d, group in groupby(raw.items(), key=lambda item: item[0][:10]):
            items, issue = checked(group, s, d, daily.get(d))
            if issue:
                self.issues.append(dict(symbol=s, day=d, reason=issue))
            days.add(d)
            sequence.extend(items)
            if d not in calendar:
                continue
            lo, hi = times(d)
            ticks = [(r[0][11:16], r[1], r[2], r[3], int(r[5])) for r in items if lo<=r[0][11:16]<hi]
            self.bars[s,d] = ticks
            # Условия и ограничение размера берём до использования текущих OHLCV.
            if data["segments"][s].get(d) == d:
                prev.clear()
                volume = 0
            self.terms[s,d] = conditions(s,d) if s in NAMES else infer(prev)
            self.volumes[s,d] = volume
            prev.extend(ticks)
            volume = next((r[4] for r in ticks if r[0]=="11:00"),0)
        for d in main:
            if d in daily and d not in days:
                self.issues.append(dict(symbol=s,day=d,reason="нет часов"))
        a = dict(symbol=s, first=min(raw), last=max(raw), hours=len(raw), days=len(days))
        for size, points, n, rest in frames(sequence, (4,8)):
            events = organize(points, main, lambda d: times(d)[1])
            self.levels[s,size] = events
            a["bars"+str(size)], a["rest"+str(size)] = n, rest
        self.audit.append(a)

    def rows(self, s, d):
        return self.bars.get((s,d), ())


def prepare():
    data = inputs()
    _, issues = scale(data, Archive(H2/"iss",offline=True))
    hourly = HoursTape(data)
    return data, hourly, issues


if __name__ == "__main__":
    data, tape, issues = prepare()
    print(tape.pages, sum(x["hours"] for x in tape.audit), tape.proof)
    print(Counter(r["reason"] for r in tape.issues), tape.issues[:3], issues[:3])
