"""Сверка независимых календарей за период, без подстановки текущих лотов задним числом."""
from datetime import datetime
from decimal import Decimal as D, InvalidOperation
import json
import re
import sys
import time

from bs4 import BeautifulSoup
from requests import RequestException
from core.tls import verified_session
from market_data.m5_terms import DOHOD, SECOND, normal
from market_data.snapshots import digest, encode, now
from research.exit_data import HOME, NAMES, inputs
from research.m1 import save

CONFIRMED={
    ("IRAO","2021-06-07"):("0.180711206896552","https://www.interrao.ru/upload/iblock/589/FS_RUS_9m2021.pdf#page=27"),
    ("IRAO","2024-06-03"):("0.325999263608046","https://www.interrao.ru/upload/iblock/60a/oksor5bh8gyoo308lna51wcaxraaqbpu/FS_RUS_6m2025.pdf#page=29"),
    ("PLZL","2020-10-20"):("240.18","https://polyus.com/ru/investors/shares/dividends/?from=en"),
    ("PLZL","2024-12-13"):("1301.75","https://polyus.com/ru/investors/shares/dividends/"),
    ("AFLT","2026-07-17"):("5.29","https://www.e-disclosure.ru/portal/event.aspx?EventId=ucHeMkic8U6e14WALscKMg-B-B"),
}


def calendar(html,first):
    tables=BeautifulSoup(html,"html.parser").select("table")
    if not tables:
        return []
    idx,col=(-1,1) if first else (0,2)
    result=[]
    for tr in tables[idx].select("tr"):
        cells=[q.get_text(" " if idx==0 else "",strip=True) for q in tr.select("td")]
        if len(cells)<=col+2 or not re.fullmatch(r"\d\d\.\d\d\.\d{4}",cells[col]):
            continue
        day=datetime.strptime(cells[col],"%d.%m.%Y").date().isoformat()
        if not "2017-02-01"<=day<="2026-12-26":
            continue
        try:
            amount=normal(cells[col+2])
        except InvalidOperation:
            continue
        if amount.is_finite() and amount>0:
            result.append([day,str(amount),cells[col-1]])
    return result


def fetch():
    (HOME/"rights").mkdir(parents=True,exist_ok=True)
    with verified_session("Investor/H2") as client:
        for s in inputs()["series"]:
            if s in NAMES:
                continue
            for tag,url in (("first",DOHOD+s.lower()),("second",SECOND.format(s))):
                dest=HOME/"rights"/(s+"."+tag+".json")
                if dest.exists():
                    continue
                time.sleep(.35)
                try:
                    page=client.get(url,timeout=14)
                    page.raise_for_status()
                except RequestException as exc:
                    print(s,tag,str(exc)[:60],flush=True)
                    continue
                values=calendar(page.content,tag=="first")
                item=dict(url=url,resolved=page.url,at=now().isoformat(),values=values)
                save(dest,encode(dict(data=item,proof=digest(item))))
                print(s,tag,len(values),flush=True)


if __name__=="__main__" and "--download" in sys.argv:
    fetch()


def records(s,tag):
    path=HOME/"rights"/(s+"."+tag+".json")
    if not path.exists():
        return [],None
    saved=json.loads(path.read_bytes())
    if digest(saved["data"])!=saved["proof"]:
        raise ValueError("Сверьте календарь выплат "+s)
    return saved["data"]["values"],saved["proof"]


def events(data,known):
    from bisect import bisect_right
    from collections import defaultdict
    from market_data import continuity
    continuity.splits()
    split=json.loads((continuity.HOME/"splits.json").read_bytes())["splits"]["data"]
    days=data["dates"]
    settlements=continuity.settlements(days)
    exdates=defaultdict(list)
    out=[]
    quality={}
    for r in known:
        out.append(dict(symbol=r["symbol"],record=r["record"],ex=r["ex"],value=r["amount"],
                        evidence="M5",factor="1",other=None))
    for s in data["series"]:
        if s in NAMES:
            continue
        # У старых кодов используем только выплаты, попавшие в период обращения.
        alias={"FIVE":"X5","TCSG":"T","MAIL":"VKCO"}.get(s,s)
        first,a=records(alias,"first")
        second,b=records(alias,"second")
        quality[s]=dict(primary=a,other=b,alias=alias)
        index=sorted(data["series"][s])
        one,two=defaultdict(list),defaultdict(list)
        for target,calendar in ((one,first),(two,second)):
            for d,amount,_ in calendar:
                if index[0]<=d<=index[-1]:
                    target[d].append(D(amount))
        for day in sorted(set(one)|set(two)):
            main,peer=sum(one[day],D(0)),sum(two[day],D(0))
            raw=main or peer
            label="оба" if main==peer else "расхождение" if main and peer else "один"
            # На нынешней шкале календарей суммы до сплита требуется вернуть к прежней акции.
            factor=D(1)
            for dt,code,before,after in split:
                if code==alias and day<dt<="2026-12-26":
                    factor*=D(after)/before
            last=max(d for d,t in settlements.items() if t<=day)
            j=bisect_right(index,last)
            if j>=len(index):
                continue
            ex=index[j]
            if raw*factor>=D(str(data["series"][s][index[j-1]][3])):
                label="масштаб"
            amount=raw*factor
            if (s,day) in CONFIRMED:
                amount=D(CONFIRMED[s,day][0])
                label="Эмитент"
            elif (s,day)==("FEES","2017-07-19"):
                # Один раз встречается на стороне покупки. Сохраняем обе суммы.
                amount=min(main,peer)
            out.append(dict(symbol=s,record=day,ex=ex,value=str(amount),evidence=label,
                            factor=str(factor),other=str(peer) if peer else None))
    for r in out:
        exdates[r["symbol"]].append(r["ex"])
    return out,quality,exdates
