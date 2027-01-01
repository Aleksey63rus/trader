"""H11. Независимая проверка переноса за коррекцию, раннего выхода и запаса хода."""
from decimal import Decimal as D

from backtesting.adapt import MAIN, resolve
from backtesting.rotation import Rotation
from backtesting.structure import friction, path
from trend_models.adapt import protect
from trend_models.structure import snap


class Extension:
    """Новая опора доступна после подтверждения. Обновление хода узнаём в конце часа."""
    def __init__(self, side, entry):
        self.side = side
        self.best = entry
        self.pending = self.ready = None
        self.broken = set()
        self.proof = {}

    def offer(self, price, known, center):
        if (known, center) in self.broken:
            return
        if not self.pending or (price-self.pending[0])*self.side > 0:
            self.pending = price, known, center

    def complete(self, stamp, high, low):
        favorable, adverse = (high,low) if self.side > 0 else (low,high)
        if self.pending and (adverse-self.pending[0])*self.side <= 0:
            self.broken.add(self.pending[1:])
            self.pending = None
        if (favorable-self.best)*self.side > 0:
            self.best = favorable
            if self.pending:
                if self.pending[1] > stamp:
                    raise ValueError("Преждевременный перенос")
                self.ready, self.pending = (self.pending, stamp), None

    def activate(self, stamp, stop):
        if self.ready:
            offer, at = self.ready
            if stamp <= at:
                raise ValueError("Незакрытый час")
            self.ready = None
            if (offer[0]-stop)*self.side > 1e-8:
                self.proof[stamp] = at
                return offer


def room(c, card, bars, fee):
    """Оценка на постановку заявки. Открытие 10:00 известно до обычного входа 11:00."""
    side, tick, lot = c["side"], c["tick"], c["lot"]
    if c["owner"] == "sweep":
        price = snap(D(str(c["threshold"]))+side*D(str(tick)), tick, -side)
    else:
        price = next((bar[1] for bar in bars if bar[0]=="10:00"), None)
    sl = protect(c,resolve(c,MAIN)[0])[0]
    levels = card["ceiling" if side>0 else "floor"]
    wall = next((value for value in levels if price and side*(value-price)>0),None)
    gross = net = None
    if wall and sl and sl > 0 and (price-sl)*side > 0:
        gross = round((wall-price)/(price-sl), 7)
        buy = side > 0
        entry, cost = friction(price,tick,lot,fee,buy)
        exit_price, profit_fee = friction(wall,tick,lot,fee,not buy)
        stop_price, loss_fee = friction(sl,tick,lot,fee,not buy)
        risk = (entry-stop_price)*side+cost+loss_fee
        if risk > 0:
            net = round(((exit_price-entry)*side-cost-profit_fee)/risk, 7)
    return dict(plan_price=price, initial_sl=sl, barrier=wall, room=gross, net_room=net)


def adjusted(c, card, net_room, *, bonus=False, soft=False):
    penalty = 10 if soft and net_room is not None and net_room < 3 else 0
    award = 10 if bonus and card["aligned"] else 0
    return dict(c, priority=c["priority"]+award-penalty)


class Transition(Rotation):
    def __init__(self, market, events=(), flip=False, gate=False, early=False):
        super().__init__(market,events,flip)
        self.gate, self.early = gate, early
        self.evidence = {}
        self.filled = []

    def extension(self, c):
        return Extension(c["side"],c["px"])

    def simulate(self, c, fee, frame):
        self.filled.append(c)
        days = self.calendar[self.number[c["start"]]:self.number[c.get("through",c["end"])]+1]
        gate = self.extension(c) if self.gate and frame else None
        result = path(c,days,self.tape[c["symbol"]],fee,frame,turns=self.turns[c["symbol"]],
                      extension=gate,early=self.early)
        if gate:
            if len(result["changes"]) != len(gate.proof)+1:
                raise ValueError("Нет подтверждения перед переносом")
            self.evidence[c["id"]] = gate.proof
        return result


def captured(trades):
    possible = sum(t["qty"]*t["mfe"] for t in trades)
    actual = sum(t["side"]*t["qty"]*(t["exit_price"]-t["price"]) for t in trades)
    return dict(available=round(possible,2), captured=round(actual,2),
                capture=round(100*actual/possible,4) if possible else None,
                avg_r=round(sum(t["r"] for t in trades)/len(trades),5) if trades else None,
                early=sum(t["reason"]=="Нет импульса" for t in trades))
