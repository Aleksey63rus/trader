"""H12. Назначение сопровождения до входа без замены начальной защиты."""
from backtesting.transition import Extension, Transition
from trend_models.transition import aligned


def choose_frame(card, side, net_room):
    if aligned(card,side) and net_room is not None and net_room>=3:
        return 0,"Перевес по позиции, запас от 3 R"
    if aligned(card,-side):
        return 4,"Встречный перевес"
    if net_room is not None and net_room<1.5:
        return 4,"Запас меньше 1,5 R"
    return 8,"Нет сильного перевеса с запасом"


class AfterRisk(Extension):
    def __init__(self,side,price,stop):
        super().__init__(side,price)
        self.threshold = price+side*abs(price-stop)

    def complete(self,stamp,high,low):
        super().complete(stamp,high,low)
        if self.ready and (self.best-self.threshold)*self.side<0:
            self.pending,self.ready = self.ready[0],None


class Pulse(Transition):
    def __init__(self,market,delayed=False):
        super().__init__(market,gate=True)
        self.delayed = delayed

    def extension(self,c):
        if self.delayed:
            return AfterRisk(c["side"],c["px"],c["sl"])
        return super().extension(c)
