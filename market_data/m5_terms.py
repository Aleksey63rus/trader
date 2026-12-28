"""Датированные условия М5. Реконструкции на изученной истории без доступа к новым сессиям."""
from datetime import date, datetime
from decimal import Decimal as D
import json
import re
import time

from market_data.m5_depth import HOME, SCALE, SYMBOLS, THROUGH, freeze
from market_data.snapshots import digest, checksum
from research.m5_history import corporate

D1 = "2023-07-31"
# До начала архива. Старые лоты сверяются с кратностью всех минут с 2015 года.
INITIAL = {"SBER":(10,"0.01"),"GAZP":(10,"0.01"),"ROSN":(10,"0.05"),"LKOH":(1,"0.1"),
           "NLMK":(10,"0.005"),"MGNT":(1,"1"),"NVTK":(10,"0.1")}
CHANGES = (
    ("NLMK","2015-04-24","2015-05-05","tick","0.01",9312),
    ("LKOH","2016-01-28","2016-02-01","tick","0.5",12030),
    ("NLMK","2018-07-20","2018-08-01","tick","0.02",20325),
    ("MGNT","2018-10-16","2018-11-01","tick","0.5",21243),
    ("NVTK","2019-01-18","2019-02-01","tick","0.2",22316),
    ("NVTK","2019-07-31","2019-09-02","lot",1,24501),
    ("ROSN","2021-07-27","2021-09-01","lot",1,35311),
    ("SBER","2025-07-21","2025-08-01","lot",1,92172),
    ("NVTK","2026-01-22","2026-02-03","tick","0.1",97046),
)
DOHOD = "https://www.dohod.ru/ik/analytics/dividend/"
SECOND = "https://smart-lab.ru/q/{}/dividend/"
ISSUERS = {"GAZP":"https://www.gazprom.ru/investors/dividends/dividends-history/",
           "MGNT":"https://www.magnit.com/ru/shareholders-and-investors/dividends/",
           "NLMK":"https://nlmk.com/ru/about/governance/equity-securities/dividends/"}


def conditions(symbol, day):
    lot, tick = INITIAL[symbol]
    for s, published, effective, kind, value, _ in CHANGES:
        if s == symbol and published < day and effective <= day:
            if kind == "lot":
                lot = value
            else:
                tick = value
    return lot, D(tick)


def periods(symbol):
    rows = []
    for day in ["2015-01-01"]+[d for s,_,d,*_ in CHANGES if s == symbol]:
        lot, tick = conditions(symbol,day)
        prior = [v for v in CHANGES if v[0] == symbol and v[2] <= day]
        tick_ref = 6189 if symbol == "NLMK" else 6833
        refs = {"lot":None,"tick":tick_ref}
        for _,_,_,kind,_,news in prior:
            refs[kind] = news
        rows.append(dict(symbol=symbol, effective=day, lot=lot, tick=str(tick),
                         lot_reference=f"https://www.moex.com/n{refs['lot']}" if refs["lot"] else None,
                         tick_reference=f"https://www.moex.com/n{refs['tick']}",
                         published=prior[-1][1] if prior else None))
    return rows


def fetch_records(home=HOME):
    """Однократная фиксация вспомогательных календарей. Повтор не подменяет принятую версию."""
    from bs4 import BeautifulSoup
    from core.tls import verified_session
    home.mkdir(parents=True, exist_ok=True)
    with verified_session("Investor/M5-securities") as client:
        for s in SYMBOLS:
            for tag, url in (("records", DOHOD+s.lower()), ("other",SECOND.format(s))):
                dest = home / f"{s}.{tag}.json"
                if dest.exists():
                    continue
                time.sleep(.25)
                resp = client.get(url, timeout=20)
                resp.raise_for_status()
                root = BeautifulSoup(resp.content,"html.parser")
                idx, col = (-1,1) if tag == "records" else (0,2)
                result = []
                for tr in root.select("table")[idx].select("tr"):
                    cells = [q.get_text(" " if idx == 0 else "",strip=True) for q in tr.select("td")]
                    if len(cells)<col+3 or not re.fullmatch(r"\d\d\.\d\d\.\d{4}",cells[col]):
                        continue
                    day = datetime.strptime(cells[col],"%d.%m.%Y").date().isoformat()
                    if "2015-01-01" <= day <= THROUGH:
                        result.append([day,cells[col+2],cells[col-1]])
                if not result and tag == "records":
                    raise ValueError(f"Нет календаря {s}")
                with dest.open("x",encoding="utf8") as f:
                    json.dump(result,f)


def normal(value):
    return D("".join(value.replace("₽","").replace(",",".").split()))


def settlement_days(main):
    """Приближение расчётного календаря торговыми днями. У выходных своя привязка в ISS."""
    return {day:main[i+lag] if i+lag<len(main) else date.max.isoformat()
            for i, day in enumerate(main) for lag in [1 if day >= D1 else 2]}


def boundary(record, rows, settlement):
    eligible = [d for d, value in settlement.items() if value <= record]
    if not eligible:
        raise ValueError("Нужен календарь до реестра")
    last = max(eligible)
    ex = next(r["date"] for r in rows if r["valid"] and r["date"] > last)
    return last, ex


def payments(symbol, rows, main, home=HOME):
    raw, other = [json.loads((home/f"{symbol}.{part}.json").read_bytes()) for part in ("records","other")]
    primary = [e for e in corporate() if e["symbol"] == symbol]
    settlement = settlement_days(main)
    result = []
    for day, value, _ in sorted(raw):
        amount = normal(value)
        if symbol == "GAZP" and day == "2017-07-20":
            amount = D("8.0397")  # Сохранить полную точность опубликованного размера за 2016 год.
        official = next((e for e in primary if e["type"] == "records" and e["date"] == day
                         and e["value"] and D(e["value"]) == amount), None)
        match = next((q for q in other if q[0] == day and normal(q[1]) == amount), None)
        declared = next((e for e in primary if e["type"] == "declarations" and D(e["value"]) == amount
                         and 0 < (date.fromisoformat(day)-date.fromisoformat(e["date"])).days < 46), None)
        last, ex = boundary(day, rows, settlement)
        if official and official["effective"] and official["effective"] != ex:
            raise ValueError(f"Различаются даты права {symbol} {day}")
        evidence = "issuer" if official else "two" if match else "declared" if declared else "single"
        if match and day >= "2017-02-01" and day[:4] != "2022":
            if datetime.strptime(match[-1],"%d.%m.%Y").date().isoformat() != last:
                raise ValueError(f"Требуется проверка расчётов {symbol} {day}")
        if day > THROUGH or amount <= 0 or day < "2015-01-01":
            raise ValueError("Неверное событие")
        result.append(dict(symbol=symbol, record=day, last=last, ex=ex, amount=str(amount), evidence=evidence,
                           source=DOHOD+symbol.lower(), issuer=official["source"] if official else ISSUERS.get(symbol),
                           other=SECOND.format(symbol) if match else None, credit=None))
    if len(set((r["record"],r["amount"]) for r in result)) != len(result):
        raise ValueError("Повтор выплаты")
    for e in primary:
        if e["type"]=="records" and not any(x["record"]==e["date"] and
                (not e["value"] or D(x["amount"]) == D(e["value"])) for x in result):
            raise ValueError("Пропущена ранее известная дата")
    return result


def source_data():
    source, dividends, proofs, terms = {}, [], {}, []
    shared = None
    for s in SYMBOLS:
        packet = freeze(s)
        rows = packet["data"]["rows"]
        proofs[s] = packet["proof"]
        main = [r["date"] for r in rows if r["primary"]]
        if not main or shared not in (None, main):
            raise ValueError("Разные основные дни")
        shared = main
        for r in rows:
            if not r["primary"]:
                continue
            lot,tick = conditions(s,r["date"])
            if (r["tape"]["unit"], r["tape"]["step"]) != (lot, tick*SCALE):
                raise ValueError(f"Кратность сделок не подтверждает параметры {s} {r['date']}")
        dividends.extend(payments(s,rows,main))
        terms.extend(periods(s))
        source[s] = rows
    proof = digest(dict(depth=proofs, terms=terms, dividends=dividends,
                        files={p.name:checksum(p) for s in SYMBOLS for tag in ("records","other")
                               for p in [HOME/f"{s}.{tag}.json"]}))
    return source, shared, dividends, terms, proof


if __name__ == "__main__":
    fetch_records()
    raw, main, dividends, terms, key = source_data()
    print(key, len(main), len(terms), len(dividends))
