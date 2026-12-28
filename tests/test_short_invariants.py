"""Генеративные проверки через бесплатный плагин Hypothesis из requirements-dev.txt."""
from datetime import date,timedelta
from decimal import Decimal as D
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st

from backtesting.portfolio import Bar
from risk.shorts import borrow,limits,total
from risk.sizing import money
from research.shorts import check_span


@settings(max_examples=150,derandomize=True)
@given(st.integers(1,5000),st.sampled_from([1,10,100]),st.integers(0,1000000),
       st.integers(0,100000),st.integers(1,2),st.sampled_from(["rules","capacity"]))
def test_multiple_orders_respect_money(price,lot,volume,reserved,level,sizing):
    q=Bar(issuer="T",sector="IND",group="IND",lot=lot,tick=".01",open=price,high=price,low=price,
          close=price,floor=".01",ceiling=1000000,available=volume)
    nav=D(100000)
    result=limits(q=q,side=-1,model="average",stop=D(price)*D("1.04"),tariff="investor",
        book={},nav=nav,available=nav-D(reserved)/level,spent=nav*D(".3"),share=D(1),level=level,
        sizing=sizing,reserved=reserved)
    assert result["qty"]%lot==0 and result["qty"]*10<=volume
    assert result["nominal"]+reserved<=level*nav
    if sizing=="rules":
        assert result["risk"]<=1000
        assert result["nominal"]<=20000
    else:
        assert result["nominal"]*3<=level*nav


@settings(max_examples=100,derandomize=True)
@given(st.dates(min_value=date(2017,1,1),max_value=date(2026,1,1)),st.integers(0,364),
       st.integers(1,500000))
def test_calendar_cost(first,days,nominal):
    a,b=str(first),str(first+timedelta(days=days))
    expected=money(D(nominal)*D(".14")*check_span(a,b))
    assert borrow(D(nominal),D(14),a,b)==expected


@settings(max_examples=100,derandomize=True)
@given(st.integers(100,500000),st.integers(1,500),st.sampled_from(["trader","investor"]))
def test_flat_round_trip_loses_only_fees(kopecks,lots,tariff):
    px=D(kopecks)/100
    sale,sf=total(px,lots*10,10,tariff,False)
    cover,cf=total(px,lots*10,10,tariff,True)
    assert sale-cover==-(sf+cf)
