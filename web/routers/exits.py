"""Разбор фактических выходов H2. Веб-часть не принимает сделок или решений."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from market_data.snapshots import ROOT, checksum,digest
from research import exit_forward
from research.exit_data import HOME
from research.exit_study import VERSION,PROTOCOL
from web.routers.m1 import templates
from web.routers.multi import ERRORS,read_edition

router=APIRouter(prefix="/exits",tags=["exits"])
RELEASE=HOME/"checked"
FILES={
    "accounts.csv":"Счета и стрессовые проверки","trades.csv":"Сделки и ход цены",
    "parts.csv":"Части позиций FIFO","fixed.csv":"При тех же входах","matches.csv":"Совпавшие сделки",
    "management.csv":"Переносы и отбор","regimes.csv":"Режим IMOEX2","equity.csv":"Капитал по дням",
    "fills.csv":"Исполнения","wide.csv":"Счета VCP","terms.csv":"Условия входа VCP",
    "scale.csv":"Масштаб цен","rights.csv":"Права и компенсации","availability.csv":"Источники выплат",
    "exclusions.csv":"Расхождения оборота","wide_orders.csv":"Решения по VCP",
    "open.csv":"Остатки в конце периода"
}


def load():
    report,key=read_edition(RELEASE,VERSION,218,FILES)
    if report["protocol"]!=PROTOCOL or len(report["wide"])!=32 or len(report["data"])!=214:
        raise ValueError("Выпуск не полон")
    return report,key


def render(report,offline=False):
    assets=ROOT/"web/static"
    return templates.get_template("exits.html").render(
        report=report,proof=digest(report),files=FILES,offline=offline,
        style=(assets/"horizon.css").read_text(encoding="utf8"),
        script=(assets/"exits.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Подготовьте локальный выпуск H2") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить отчёт") from exc


@router.get("/files/{name}",response_class=FileResponse)
def table(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        report,key=load()
        path=RELEASE/key/name
        if checksum(path)!=report["files"][name]:
            raise ValueError("Изменилась таблица")
        return FileResponse(path,media_type="text/csv",filename=name)
    except ERRORS as exc:
        raise HTTPException(503,"Сверьте таблицы H2") from exc


@router.get("/forward")
def observations():
    try:
        return JSONResponse(exit_forward.status(),headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Проверьте журнал наблюдений") from exc
