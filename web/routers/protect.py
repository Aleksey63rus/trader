"""Выпуск H5 только для чтения. Данные и таблицы привязаны к версии отчёта."""
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.protect_study import HOME, VERSION, PROTOCOL
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/protect",tags=["protect"])
RELEASE = HOME/"checked"
FILES = {
    "accounts.csv":"Все расчёты", "positions.csv":"Позиции и остатки", "executions.csv":"Исполнения",
    "protection.csv":"Активация и переносы SL", "objectives.csv":"Пересмотр и касание TP",
    "retries.csv":"Повторные покупки", "direct.csv":"Фиксированные входы",
    "equity.csv":"Капитал по дням", "months.csv":"Составы топ-30",
    "checks.csv":"Устойчивость", "payments.csv":"Поправка по выплатам",
}


def load():
    report,key = read_edition(RELEASE,VERSION,1080,FILES)
    if (report["protocol"]!=PROTOCOL or len(report["labels"])!=18 or
            len(report["assets"])!=108 or len(report["months"])!=119):
        raise ValueError("Неполный выпуск H5")
    return report,key


def render(report,embedded=None):
    base = ROOT/"web/static"
    return templates.get_template("protect.html").render(
        meta=report,proof=digest(report),files=FILES,embedded=embedded,
        style="\n".join((base/k).read_text(encoding="utf8") for k in ("horizon.css","protect.css")),
        script=(base/"protect.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нет локального выпуска H5") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка H5 не пройдена") from exc


def checked(name,edition,asset):
    try:
        report,key = load()
        directory = report["assets" if asset else "files"]
        if name not in directory or Path(name).name!=name:
            raise HTTPException(404,"Файл отсутствует")
        if edition!=key:
            raise HTTPException(409,"Обновите страницу H5")
        path = RELEASE/key/name
        if checksum(path)!=directory[name]:
            raise ValueError("Файл изменён")
        if asset:
            return FileResponse(path,media_type="application/json")
        return FileResponse(path,filename=name,media_type="text/csv")
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить файл H5") from exc


@router.get("/data/{name}",response_class=FileResponse)
def payload(name:str,edition:str):
    return checked(name,edition,True)


@router.get("/files/{name}",response_class=FileResponse)
def download(name:str,edition:str):
    return checked(name,edition,False)
