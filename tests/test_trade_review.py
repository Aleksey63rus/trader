"""Сверка таблицы сделок без локальных котировок и без подмены тикера."""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from research import trade_review as review
from web.routers import fractals


def test_sample_stays_in_group_and_never_fills_missing_sign_with_zero():
    rows = [dict(id=str(i),source=str(i),ticker="SBER",net=i) for i in range(10)]
    rows.append(dict(id="other",source="GAZP",ticker="GAZP",net=-100))
    a = review.sample(rows,"H3","four")
    assert a[0] in {str(i) for i in range(1,10)}
    assert a[1] is None
    rows.append(dict(id="negative",source="SBER",ticker="SBER",net=-0.01))
    assert review.sample(rows[::-1],"H3","four")==[a[0],"negative"]


def closing():
    def fill(kind,qty,price,amount,reason,sl):
        return dict(kind=kind,source="SBER/2023-01-10/channel",model="channel",side=1,
                    price=str(price),amount=str(amount),fee="1",quantity=qty,reason=reason,
                    symbol="SBER",stop=sl)
    events = [
        ("2023-01-11 10:01",fill("entry",4,100,401,"Вход",96)),
        ("2023-01-11 11:02",fill("exit",2,105,209,"Часть",96)),
        ("2023-01-11 14:10",fill("exit",2,99,197,"Защита",100)),
    ]
    moves = [dict(day="2023-01-11",time="11:01",kind="move",stop=100)]
    data = dict(series={"SBER":{"2023-01-10":[99,103,98,100],"2023-01-11":[100,108,98,99]}},panel={})
    return events,moves,data


def test_partial_sale_and_sl_can_be_profitable():
    events,moves,data = closing()
    item = review.summarize("H2","part","example",events,moves,data)
    assert (item["close"],item["gross"],item["fees"],item["net"])==(102,8,3,5)
    assert item["code"]=="SL" and item["partial"]==2
    assert [x["price"] for x in item["stops"]]==[96,100]
    assert "часть" in item["why"]
    assert review.summarize("H2","part","open",events[:-1],moves,data) is None
    with pytest.raises(ValueError,match="Стоп"):
        review.summarize("H2","part","missing",events,[],data)
    events[-1][1]["amount"]="200"
    with pytest.raises(ValueError,match="Деньги"):
        review.summarize("H2","part","wrong",events,moves,data)


def test_touch_does_not_use_end_of_minute_information_early():
    item = review.summarize("H2","part","example",*closing())
    tape = SimpleNamespace(rows=lambda *_: [("10:00",0,120,91),("11:01",0,110,98),("14:09",0,105,99)])
    assert review.contact(item,tape,["2023-01-11"])=="2023-01-11 14:09"
    item["stops"][1]["known"]="2023-01-11 11:00"
    assert review.contact(item,tape,["2023-01-11"])=="2023-01-11 11:01"


def test_missing_and_damaged_report_are_not_substituted(monkeypatch,tmp_path):
    monkeypatch.setattr(fractals,"HOME",tmp_path)
    root = tmp_path/"review"
    root.mkdir()
    (root/"published").write_text("../elsewhere")
    with pytest.raises(HTTPException) as caught:
        fractals.sber("T097")
    assert caught.value.status_code==503
    with pytest.raises(HTTPException) as denied:
        fractals.sber_export("review.json")
    assert denied.value.status_code==404
    with pytest.raises(ValueError):
        review.close_reason("H3","four","channel",1,"Неизвестно",None)
