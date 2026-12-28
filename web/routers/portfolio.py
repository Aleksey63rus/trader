"""Изолированная лаборатория М4. Запись только по явному сохранению точки."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import Field

from backtesting.examples import A, CASH_ONLY, TITLES, bar, examples
from backtesting.portfolio import Scenario, simulate
from backtesting.replay import pack, resume, save_point
from market_data.portfolio_coverage import inspect as inspect_inputs
from market_data.snapshots import ROOT, digest
from risk.sizing import Code, Inventory, LIMITS, Model, Money, Policy, Protection, Quote, ZERO, size
from web.routers.m1 import home as m1_home, templates


def local_lab(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if request.method == "POST":
        origin = request.headers.get("origin")
        if (request.headers.get("x-investor-lab") != "m4"
                or (origin and urlsplit(origin).netloc != request.headers.get("host"))):
            raise HTTPException(403, "Откройте симулятор на этом компьютере")


router = APIRouter(tags=["portfolio"], dependencies=[Depends(local_lab)])


class Calculator(Model):
    symbol: Code
    cash: Money
    policy: Policy
    quote: Quote
    protection: Protection
    case: Scenario | None = None
    through: int | None = Field(default=None, ge=1, le=366, strict=True)


class Run(Model):
    case: Scenario
    save_at: int | None = Field(default=None, ge=1, le=366, strict=True)


class Restore(Model):
    key: str = Field(pattern=r"^[a-f0-9]{64}$")


def home() -> Path:
    return Path(os.environ.get("INVESTOR_M4_HOME") or ROOT / "data" / "journals" / "m4")


@contextmanager
def checked():
    try:
        yield
    except (ValueError, ArithmeticError, OverflowError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, "Не удалось прочитать или записать контрольную точку") from exc


@router.post("/api/m4/size")
def estimate(input: Calculator) -> dict:
    with checked():
        policy = input.policy
        book, due = Inventory(cash=input.cash, peak=input.cash), ZERO
        if input.case:
            book = simulate(input.case, until=input.through)[-1].account
            policy, due = input.case.policy, book.due()
        return size(book, due, policy, input.symbol, input.quote, input.protection)


@router.post("/api/m4/run")
def run(input: Run) -> dict:
    with checked():
        days = simulate(input.case, until=input.save_at)
        data = pack(input.case, days)
        key = save_point(home(), input.case, days) if input.save_at else None
        return dict(data, proof=digest(data), key=key)


@router.post("/api/m4/restore")
def restore(input: Restore) -> dict:
    with checked():
        return resume(home(), input.key)


@router.get("/api/m4/examples")
def samples() -> dict:
    with checked():
        cases = {}
        for name, case in examples().items():
            data = pack(case, simulate(case))
            title, description = TITLES[name]
            cases[name] = dict(data, title=title, description=description, proof=digest(data))
        quote = Quote(**bar().model_dump(exclude={"high", "low", "close"}))
        calculator = Calculator(symbol=A, cash=12030, policy=CASH_ONLY, quote=quote, protection=Protection(stop=96))
        return dict(cases=cases, limits=LIMITS, standard=Policy().model_dump(mode="json"),
                    calculator=calculator.model_dump(mode="json"), result=json.loads(json.dumps(estimate(calculator), default=str)))


def render(data, *, offline=False):
    static = Path(__file__).resolve().parents[1] / "static"
    return templates.get_template("portfolio.html").render(
        data=data, offline=offline, coverage=not offline, pilot=not offline,
        css=(static / "portfolio.css").read_text(encoding="utf8") if offline else "",
        js=(static / "portfolio.js").read_text(encoding="utf8") if offline else "")


@router.get("/portfolio", response_class=HTMLResponse)
def page() -> str:
    return render(samples())


def render_coverage(report, *, offline=False):
    css = Path(__file__).resolve().parents[1] / "static" / "portfolio.css"
    return templates.get_template("portfolio_coverage.html").render(
        report=report, offline=offline, css=css.read_text(encoding="utf8") if offline else "")


@router.get("/portfolio/data", response_class=HTMLResponse)
def coverage_page() -> str:
    try:
        return render_coverage(inspect_inputs(m1_home()))
    except FileNotFoundError as exc:
        raise HTTPException(404, "Нет полного снимка М1 для проверки") from exc
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        raise HTTPException(503, "Проверка версии или структуры данных М1 не пройдена") from exc
