"""H3. Изменяем защиту открытой позиции. Все входы и расчёты денег остаются в H2."""
from decimal import Decimal as D

from backtesting.exit_rules import Managed
from trend_models.fractal_stop import lift, progress

RULES = {
    "add": "Дневной контроль М6–М8 + PA",
    "even": "К входу после 1R",
    "steps": "Ступени по 1R",
    "four": "4Ч · дальний из двух",
    "eight": "8Ч · дальний из двух",
    "one4": "4Ч · последний",
    "one8": "8Ч · последний",
    "two": "2Ч · дальний из двух",
    "daily": "1Д · дальний из двух",
    "fib": "1Д · фрактал в кластере Фибоначчи",
    "safe4": "1R и пара 4Ч",
    "safe8": "1R и пара 8Ч",
    "ride": "Пара 8Ч и разворот сильного движения",
    "turn": "1R и последний 4Ч после разворота",
}
EXTRA = ("add", "even", "four", "eight", "safe4", "safe8", "steps")
FRAME = {"four":4, "eight":8, "one4":4, "one8":8, "two":2, "daily":24, "fib":24,
         "safe4":4, "safe8":8, "ride":8, "turn":4}
PAIR = {"four","eight","two","daily","safe4","safe8","ride"}


class Structural(Managed):
    @property
    def dynamic(self):
        return self.rule != "add"

    def __init__(self, v, tape, t):
        super().__init__(v, tape, t)
        self.started = {}
        self.strong = set()
        self.tighten = set()

    def fill(self, d, p, part, entry, why):
        super().fill(d, p, part, entry, why)
        if entry:
            self.started[p.source] = d+" "+part["time"]

    def stop_frame(self):
        return FRAME.get(self.rule)

    def scheduled(self, d, p):
        frame = self.stop_frame()
        if not frame or self.rule == "turn" and p.source not in self.tighten:
            return ()
        return self.v.levels[p.symbol, frame].get((d, p.side), ())

    def paired(self):
        return self.rule in PAIR

    def apply_change(self, d, p, tag, event):
        if event.known <= self.started[p.source] or self.rule == "fib" and not event.zone:
            return False
        if event.known > d+" "+tag or event.side != p.side:
            raise ValueError("Слишком ранний перенос или неверное направление")
        old = p.stop
        if not lift(p, event.stop(p.tick, self.paired())):
            return False
        self.log.append(dict(kind="move", source=p.source, symbol=p.symbol, day=d, time=tag,
            side=p.side, entry=str(self.track[p.symbol].price), stop=str(p.stop), before=str(old),
            frame=event.frame, known=event.known, center=event.center, level=str(event.level),
            previous=str(event.previous) if event.previous else None, prior=event.prior_time,
            tick=str(p.tick), zone=event.zone))
        return True

    def advance(self, p, tracker, bar, atr):
        if self.rule == "even":
            return super().advance(p, tracker, bar, atr)
        if self.rule == "ride":
            best = D(str(bar[2 if p.side > 0 else 3]))
            if (best-tracker.best)*p.side > 0:
                tracker.best = best
        if self.rule in ("safe4","safe8","steps","turn"):
            return progress(p, tracker, bar, self.rule == "steps")
        return False

    def decide(self, d, closes):
        super().decide(d, closes)
        if self.rule not in ("ride", "turn") or d not in self.v.main:
            return
        for s, p in self.book.items():
            if s in self.exit or p.source in self.tighten:
                continue
            track = self.track[s]
            trend = self.v.trend[s][d]
            if (track.best-track.price)*p.side >= 2*track.risk and trend == p.side:
                self.strong.add(p.source)
            if p.source not in self.strong:
                continue
            note = self.v.notes.get(d, {}).get(s)
            reverse = note and note["pa"] and not note["excluded"] and note["side"] == -p.side
            if trend == -p.side or reverse:
                if self.rule == "ride":
                    self.exit[s] = "Сигнал"
                else:
                    self.tighten.add(p.source)
                self.log.append(dict(kind="turn", day=d, symbol=s, source=p.source, side=p.side,
                    cause="PA" if reverse else "Структура", best=str(track.best), entry=str(track.price)))
