"""H4. Строгое чтение зафиксированной серии расчётов, без изменения счетов."""
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.target_study import HOME, VERSION, PROTOCOL
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/targets",tags=["targets"])
RELEASE = HOME/"checked"
FILES = {
    "accounts.csv":"Портфели и просадки","trades.csv":"Сделки и лучший ход",
    "orders.csv":"Цели и доли","fills.csv":"Исполнения и комиссии",
    "changes.csv":"Переносы, касания и режимы","after.csv":"Движение после стопа",
    "retries.csv":"Повторные входы","direct.csv":"Одинаковые входы",
    "balances.csv":"Капитал по дням","residual.csv":"Остатки в отдельных периодах",
}


def load():
    report,key=read_edition(RELEASE,VERSION,404,FILES)
    if (report["protocol"]!=PROTOCOL or len(report["stats"])!=32 or len(report["labels"])!=16
            or len(report["assets"])!=40):
        raise ValueError("Неполный выпуск")
    return report,key


def render(report, offline=None):
    assets=ROOT/"web/static"
    return templates.get_template("targets.html").render(
        meta=report,proof=digest(report),files=FILES,embedded=offline,
        style=(assets/"horizon.css").read_text(encoding="utf8")+"\n"+(assets/"targets.css").read_text(encoding="utf8"),
        script=(assets/"targets.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен выпуск H4 на этом компьютере") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить выпуск H4") from exc


def checked(name,edition,asset):
    try:
        report,key=load()
        names=report["assets" if asset else "files"]
        if name not in names or not name.replace("-","").replace("_","").replace(".","").isalnum():
            raise HTTPException(404,"Файл не опубликован")
        if edition is not None and edition!=key:
            raise HTTPException(409,"Обновите страницу выпуска")
        path=RELEASE/key/name
        if checksum(path)!=names[name]:
            raise ValueError("Контрольная сумма")
        if asset:
            return FileResponse(path,media_type="application/json")
        return FileResponse(path,filename=name,media_type="text/csv")
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить файл H4") from exc


@router.get("/data/{name}",response_class=FileResponse)
def payload(name:str,edition:str):
    return checked(name,edition,True)


@router.get("/files/{name}",response_class=FileResponse)
def download(name:str,edition:str|None=None):
    return checked(name,edition,False)
