"""Выбор ответственного за позицию и допустимое распределение риска М7."""
from decimal import Decimal as D

from risk.targets import FAMILY


def signals(items, owner=None, *, confirm=False, reverse=False):
    """Только состояния текущего закрытия. Повтор одной модели не даёт второго голоса."""
    states = {}
    for model, state in items:
        if model not in FAMILY or state not in ("enter","exit","hold","flat","unknown"):
            raise ValueError("Неизвестный сигнал")
        if model in states and states[model] != state:
            raise ValueError("Разные состояния одной модели")
        states[model] = state
    entries = sorted(m for m,v in states.items() if v=="enter")
    exits = sorted(m for m,v in states.items() if v=="exit")
    support = sorted(m for m,v in states.items() if FAMILY[m]=="trend" and v in ("enter","hold"))
    eligible = [m for m in entries if not confirm or FAMILY[m]!="trend" or len(support)>=2]
    result = dict(entries=entries, exits=exits, support=support, eligible=eligible,
                  owner=owner, conflict=bool(entries and exits))
    if owner:
        action = "sell" if owner in exits else "keep"
    elif entries and exits:
        action = "conflict"
    elif entries and not eligible:
        action = "confirm"
    elif eligible:
        result["owner"] = eligible[-1] if reverse else eligible[0]
        action = "buy"
    else:
        action = "none"
    return dict(result,action=action)


def weights(models, mode):
    families = sorted({FAMILY[m] for m in models})
    if mode=="weighted":
        if families!=["mean","strength","trend"]:
            raise ValueError("Нужны три семейства")
        return {"trend":D(".50"),"mean":D(".25"),"strength":D(".25")}
    return {f:D(1) if mode=="pool" else D(1)/len(families) for f in families}


def modifier(features, primary, mode, symbol, issue, others):
    if mode=="vol":
        sigma = features.sigma(symbol,issue)
        factor = 0 if sigma is None else min(1,.02/sigma) if sigma else 1
        return D(str(factor)), "Волатильность"
    if mode=="corr":
        for name in sorted(others):
            pair = features.pair(symbol,name,issue)
            if pair is None or pair>=.75:
                return D(0), "Нет окна корреляции" if pair is None else "Корреляция с "+name
    if mode=="half":
        return D(".5"), "Половина риска"
    if mode in ("primary","regime"):
        ctx = (primary if mode=="primary" else features.context).get(issue)
        if ctx and ctx["reduce"]:
            return D(".5"), "Состояние IMOEX2"
    return D(1), ""
