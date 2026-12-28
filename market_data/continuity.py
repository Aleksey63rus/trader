"""Проверка паузы 2022 года, независимого графика и дивидендных прав."""
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal as D
import json
import time

from core.tls import verified_session
from market_data.m5_iss import Archive, SYMBOLS, candles, THROUGH
from market_data.snapshots import ROOT, digest, checksum

HOME = ROOT/"data/research/m5_continuity_20261228"
ALOR = "https://api.alor.ru/md/v2/history"
SPLITS = "https://iss.moex.com/iss/statistics/engines/stock/splits.json"
SPLIT_DIGEST = "0862e630659b955715d00508d8f8f0f9a1a6f2896c98ab89ad3a23850ff095c0"
CHECK = ("2022-01-24","2022-02-22","2022-02-25","2022-03-24")
NV = "https://www.novatek.ru/ru/investors/dividends/payments/?id_4=520"
NV_RECORDS = {"2021-10-11":"27.67","2022-05-05":"43.77","2022-10-09":"45",
              "2023-05-03":"60.58","2023-10-10":"34.50","2024-03-26":"44.09",
              "2024-10-11":"35.50","2025-04-28":"46.65","2025-10-06":"35.50","2026-04-13":"47.23"}
# Привязка платёжного периода к отчётности. Указана именно сумма, не день получения на счёт.
AMOUNTS = {
    "GAZP":("https://www.gazprom.ru/investors/dividends/dividends-history/",
            {"2017-07-20":"8.0397","2018-07-19":"8.04","2019-07-18":"16.61",
             "2020-07-16":"15.24","2021-07-15":"12.55","2022-10-11":"51.03"}),
    "MGNT":("https://www.magnit.com/ru/shareholders-and-investors/dividends/",
            {"2017-06-23":"67.41","2017-09-15":"115.51","2018-07-06":"135.5",
             "2018-12-21":"137.38","2019-06-14":"166.78","2020-01-10":"147.19","2020-06-19":"157",
             "2021-01-08":"245.31","2021-06-25":"245.31","2021-12-31":"294.37","2024-01-11":"412.13"})}


def split_check(table):
    """В этом выпуске количество акций не корректируется без отдельной сверки."""
    if table["columns"] != ["tradedate", "secid", "before", "after"]:
        raise ValueError("Изменился формат реестра дроблений")
    rows = sorted(row for row in table["data"] if "2017-02-01" <= row[0] <= THROUGH)
    codes = set(SYMBOLS) | set(SYMBOLS.values())
    for day, symbol, before, after in rows:
        if symbol in codes:
            raise ValueError(f"Требуется пересчёт количества, цены и защиты {symbol} {day} {before}:{after}")
    proof = digest(rows)
    if proof != SPLIT_DIGEST:
        raise ValueError("Требуется сверка списка дроблений и консолидаций ISS")
    return dict(source=SPLITS, rows=len(rows), proof=proof)


def splits():
    return split_check(json.loads((HOME/"splits.json").read_bytes())["splits"])


def fetch():
    """Публичные свечи и реестр дроблений. Сохранённые ответы не заменяются."""
    HOME.mkdir(exist_ok=True,parents=True)
    archive = Archive(HOME/"iss")
    with verified_session("Investor/Research") as c:
        path = HOME/"splits.json"
        if not path.exists():
            response = c.get(SPLITS,params={"iss.meta":"off"},timeout=25)
            response.raise_for_status()
            split_check(response.json()["splits"])
            with path.open("xb") as f:
                f.write(response.content)
        print(splits())
        for s in SYMBOLS:
            path = HOME/(s+".alor.json")
            if not path.exists():
                response = c.get(ALOR,params=dict(exchange="MOEX",symbol=s,instrumentGroup="TQBR",tf="D",
                                 splitAdjust="false",format="Simple",**{"from":1640995200,"to":1672531199}),timeout=25)
                response.raise_for_status()
                broker_days(response.json()["history"])
                with path.open("xb") as f:
                    f.write(response.content)
                time.sleep(10)
            for day in CHECK:
                candles(archive.get,s,1,day,day)


def broker_days(rows):
    result = {}
    for x in rows:
        d = datetime.fromtimestamp(x["time"],timezone.utc).date().isoformat()
        if (d in result or d[:4]!="2022" or not 0<x["low"]<=min(x["open"],x["close"])
                <=max(x["open"],x["close"])<=x["high"] or x["volume"]<=0):
            raise ValueError("Некорректная свеча брокера")
        result[d] = x
    return result


def compare(source):
    archive = Archive(HOME/"iss",offline=True)
    out, minutes, broker = [],{},{}
    keys = ("open","high","low","close")
    for s in SYMBOLS:
        path = HOME/(s+".alor.json")
        broker[s] = checksum(path)
        other = broker_days(json.loads(path.read_bytes())["history"])
        base = {x["date"]:x for x in source[s] if x["valid"] and x["date"][:4]=="2022"}
        if set(base)!=set(other) or len(base)!=234 or any("2022-02-25"<d<"2022-03-24" for d in base):
            raise ValueError("Нужно разобрать календарь "+s)
        for d,x in sorted(base.items()):
            mismatch = [k for k in keys if D(str(x[k]))!=D(str(other[d][k]))]
            if mismatch or d in CHECK:
                bars = candles(archive.get,s,1,d,d)
                values = (bars[min(bars)]["open"],max(v["high"] for v in bars.values()),
                          min(v["low"] for v in bars.values()),bars[max(bars)]["close"])
                if any(x[k]!=v for k,v in zip(keys,values)):
                    raise ValueError("Нет подтверждения ISS "+s+d)
                minutes[s+d] = digest(bars)
            out.append(dict(symbol=s,day=d,**{k:x[k] for k in keys},
                            **{"alor_"+k:other[d][k] for k in keys},difference=mismatch,checked=s+d in minutes))
    return out,digest([out,minutes,broker])


def events(payments):
    from research.m5_history import corporate
    declared = corporate()
    data, found = [],set()
    for raw in payments:
        x = dict(raw)
        s,d = x["symbol"],x["record"]
        if not "2017-02-01"<=x["ex"]<=THROUGH:
            continue
        if s=="NVTK" and d in NV_RECORDS:
            if D(x["amount"])!=D(NV_RECORDS[d]):
                raise ValueError("Расхождение с историей НОВАТЭКа")
            x.update(evidence="issuer",issuer=NV)
            found.add(d)
        if d=="2022-05-05" and s=="NVTK":
            if (x["last"],x["ex"])!=("2022-04-29","2022-05-04"):
                raise ValueError("Майские праздники 2022 года")
            x["other"]="https://bcs-express.ru/novosti-i-analitika/rossiyskiy-rynok/2022705933-ozhidaemye-sobytiia-na-29-aprelia"
        if s in AMOUNTS and d in AMOUNTS[s][1]:
            if D(x["amount"])!=D(AMOUNTS[s][1][d]):
                raise ValueError("Изменился размер платежа")
            if x["evidence"]=="two":
                x.update(evidence="amount",issuer=AMOUNTS[s][0])
        if s=="NLMK" and x["evidence"]=="two":
            # Сопоставление ранее проверенных объявлений М1 с суммой в двух календарях.
            for item in declared:
                if item["type"]=="declarations" and item["symbol"]==s and D(item["value"])==D(x["amount"]):
                    days = (datetime.fromisoformat(d)-datetime.fromisoformat(item["date"])).days
                    if 0<days<46:
                        x.update(evidence="amount",issuer=item["source"])
        if x["evidence"] not in ("issuer","amount","two") or (d[:4]=="2022" and x["evidence"]!="issuer"):
            raise ValueError("Нет подтверждения "+s+d)
        data.append(x)
    if found!=set(NV_RECORDS) or len(data)!=106:
        raise ValueError("Неполный реестр")
    return data


def settlements(calendar):
    from market_data.m5_terms import settlement_days
    days = settlement_days(calendar)
    # Плановые рублёвые расчёты Т+2. Наличие сделки клиента этим не подтверждается.
    days.update({"2022-02-24":"2022-02-28","2022-02-25":"2022-03-01"})
    return days


if __name__=="__main__":
    from research.m678_data import read
    fetch()
    src,_,payments,_,_ = read()
    check,key = compare(src)
    print(key,len(check),sum(bool(r["difference"]) for r in check),Counter(r["evidence"] for r in events(payments)))
