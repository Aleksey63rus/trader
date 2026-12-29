"""Дневной сигнал срыва отскока. Вход в следующую доступную сессию по правилам М5."""
from collections import deque
from decimal import Decimal as D


def opportunities(days, rows, index, ex_dates):
    """Последовательный расчёт, пропуск прерывает соответствующее окно."""
    stocks, benchmark = deque(maxlen=21), deque(maxlen=21)
    for day in days:
        row = rows.get(day)
        value = index.get(day)
        if not value or value <= 0:
            benchmark.clear()
        else:
            benchmark.append(D(str(value)))
        if not row or not row.get("close") or not row.get("low") or not row.get("open"):
            stocks.clear()
            continue
        price = D(str(row["close"]))
        stocks.append((price, D(str(row["low"]))))
        if len(stocks) < 20:
            continue
        mean = sum(x[0] for x in list(stocks)[-20:])/20
        if not (stocks[-2][0] > stocks[-3][0] and price < stocks[-2][1]
                and price < D(str(row["open"])) and price < mean):
            continue
        known = len(benchmark) == len(stocks) == 21
        bear = weak = r_stock = r_index = None
        if known:
            bear = (benchmark[-1]*20 < sum(list(benchmark)[1:]) and benchmark[-1] < benchmark[-6])
            weak = price*benchmark[0] < benchmark[-1]*stocks[0][0]
            r_stock = round(float((price/stocks[0][0]-1)*100), 6)
            r_index = round(float((benchmark[-1]/benchmark[0]-1)*100), 6)
        yield dict(day=day, close=float(price), high=row["high"], low_prev=float(stocks[-2][1]),
                   mean20=round(float(mean),6), stock_pct=r_stock, index_pct=r_index,
                   ex=day in ex_dates, known=known, bear=bear, weak=weak)


def accepts(row, gate):
    if row["ex"]:
        return False
    if gate == "open":
        return True
    if not row["known"]:
        return False
    return {"known":True, "bear":row["bear"], "weak":row["weak"],
            "both":row["bear"] and row["weak"]}[gate]
