"""Дополнительный тест после разбора вытеснения. Основной протокол остаётся прежним."""
from functools import partial
import sys

from backtesting.adapt import MODELS,queue,include
from backtesting.structure import account
from market_data.snapshots import digest,encode
from research.adapt_data import prepare
from research.adapt_study import HOME,load_choice,audit,extended,WINDOWS,CHOICE
from research.m1 import save
from trend_models.adapt import predict

from research.adapt_config import EXTRA


def run(verify=False):
    records = load_choice()
    cards = {q["id"]:q for q in records["cards"]}
    b,market,items = prepare()
    # Повторить фиксированное решение без каких-либо меток начиная с 2024.
    new = [c for c in items if c["day"]>="2024-01-01"]
    prefix = predict(new,[q for q in records["examples"] if q["end"]<"2024-01-01"])
    if any(prefix[c["id"]]["fixed"]!=cards[c["id"]]["fixed"] for c in new):
        raise ValueError("Влияние будущих исходов на фиксированный выбор")
    for c in items:
        c["decision"] = cards[c["id"]]
    rows,curve,reasons = {},{},{}
    for p,(lo,hi) in WINDOWS.items():
        for name,(_,base) in EXTRA.items():
            plan = MODELS[base][1]
            cases = [c for c in items if lo<=c["day"] and c["end"]<=hi and include(c,plan)]
            for tariff in ("investor","trader"):
                key = p+"/"+tariff+"/both/"+name
                a = account(market,cases,b["dates"][p],plan,tariff,True,planner=partial(queue,residual=True))
                audit(key,a)
                rows[key] = extended(a)
                curve[key] = a["curve"]
                reasons[key] = a["reasons"]
    result = dict(source=CHOICE,prefix=len(new),accounts=rows,curves=curve,reasons=reasons)
    dest = HOME/"residual.json"
    if not verify:
        save(dest,encode(result))
    if dest.read_bytes()!=encode(result):
        raise ValueError("Отличие дополнительных счетов")
    print(digest(result),len(rows),len(new))


if __name__=="__main__":
    run("--verify" in sys.argv)
