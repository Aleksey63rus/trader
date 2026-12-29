"""Локальный отчёт H1 и изолированная запись ответов в слепом упражнении."""
import json
import os
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from market_data.snapshots import ROOT, checksum, digest
from research import horizon_blind as blind
from research.horizon_data import HOME as ARCHIVE, VERSION, PROTOCOL, SOURCE
from web.routers.m1 import templates
from web.routers.multi import ERRORS,read_edition

router = APIRouter(prefix="/horizon",tags=["horizon"])
HOME=ARCHIVE/"checked"
HEADERS = {"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}
FILES = {
    "summary.csv":"372 счёта", "extra.csv":"VCP дополнительно", "trades.csv":"Сделки",
    "timing.csv":"Проверка 2Ч и 1Ч", "daily.csv":"Капитал по дням",
    "universe.csv":"Состав по месяцам", "coverage.csv":"Качество истории",
    "missing.csv":"Пропуски и фильтры", "ratings.csv":"Сила и режим", "spread.csv":"Лидеры и отстающие",
    "signals.csv":"Дневные наблюдения", "study.csv":"Сводка по годам",
    "close.csv":"Проверка закрытий", "initial.csv":"До сверки индекса",
}


def book():
    return Path(os.environ.get("INVESTOR_HORIZON_BOOK") or ROOT/"data/journals/m678/horizon_blind.sqlite")


def load():
    data,key=read_edition(HOME,VERSION,372,FILES)
    if (data["protocol"]!=PROTOCOL or data["source"]!=SOURCE or len(data["extra"])!=46
            or len(data["labels"])!=24 or data["cards"]!=120):
        raise ValueError("Неверный протокол")
    return data,key


def render(report,offline=False):
    return templates.get_template("horizon.html").render(
        report=report,offline=offline,proof=digest(report),files=FILES,
        style=(ROOT/"web/static/horizon.css").read_text(encoding="utf8"),
        script=(ROOT/"web/static/horizon.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load()[0]),headers=HEADERS)
    except FileNotFoundError as exc:
        raise HTTPException(404,"Локальный выпуск ещё не подготовлен") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Ошибка сверки отчёта") from exc


@router.get("/files/{name}",response_class=FileResponse)
def download(name:str):
    if name not in FILES:
        raise HTTPException(404,"Неизвестная таблица")
    try:
        data,key=load()
        path=HOME/key/name
        if checksum(path)!=data["files"][name]:
            raise ValueError("Изменились данные")
        return FileResponse(path,media_type="text/csv",filename=name,headers=HEADERS)
    except ERRORS as exc:
        raise HTTPException(503,"Ошибка сверки таблицы") from exc


def cards():
    data,key=load()
    items=json.loads((HOME/key/"cards.json").read_bytes())
    if len(items)!=data["cards"] or digest(items)!=data["deck"]:
        raise ValueError("Изменились задания")
    return data["deck"],items


@router.get("/blind",response_class=HTMLResponse)
def exercise():
    return HTMLResponse(templates.get_template("horizon_blind.html").render(
        style=(ROOT/"web/static/horizon.css").read_text(encoding="utf8"),
        script=(ROOT/"web/static/horizon_blind.js").read_text(encoding="utf8")),headers=HEADERS)


class Decision(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    token: str = Field(pattern="^[a-f0-9]{64}$")
    choice: int = Field(ge=-1,le=1)


@router.get("/blind/state")
def current():
    try:
        key,items=cards()
        return JSONResponse(blind.state(key,items,blind.history(book(),key,items)),headers=HEADERS)
    except (*ERRORS,sqlite3.Error) as exc:
        raise HTTPException(503,"Задания или история решений недоступны") from exc


@router.post("/blind/answer")
def decide(body:Decision, request:Request):
    origin=request.headers.get("origin")
    if (request.headers.get("x-investor-blind")!="h1" or
            origin and urlsplit(origin).netloc!=request.headers.get("host")):
        raise HTTPException(403,"Ответ разрешён только из лаборатории")
    try:
        key,items=cards()
        return JSONResponse(blind.submit(book(),key,items,body.token,body.choice),headers=HEADERS)
    except blind.Conflict as exc:
        raise HTTPException(409,str(exc)) from exc
    except (*ERRORS,sqlite3.Error) as exc:
        raise HTTPException(503,"Не удалось сверить ответ с историей") from exc


@router.get("/blind/history.csv")
def completed():
    try:
        key,items=cards()
        data=blind.export(book(),key,items)
        return Response(data,media_type="text/csv",
            headers={**HEADERS,"Content-Disposition":"attachment; filename=blind-history.csv"})
    except (*ERRORS,sqlite3.Error) as exc:
        raise HTTPException(503,"Ошибка выгрузки решений") from exc
