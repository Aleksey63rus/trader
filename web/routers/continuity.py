"""Проверенная локальная ведомость М5, включая остановку 2022 года."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.continuity import HOME
from market_data.snapshots import checksum
from web.routers.multi import ERRORS, read_edition, render as page

router=APIRouter()
FILES={"summary.csv":"165 расчётов","broker.csv":"Свечи биржи и АЛОР","payouts.csv":"Права на выплаты",
       "orders.csv":"Заявки и паузы","fills.csv":"Исполнения по минутам","daily.csv":"Состояние счетов",
       "bridge.csv":"До и после перерыва"}


def load(home):
    return read_edition(home,"continuity-1",165,FILES)


def render(data,offline=False):
    return page(data,offline,name="continuity",files=FILES)


@router.get("/continuity",response_class=HTMLResponse)
def report():
    try:
        return HTMLResponse(render(load(HOME)[0]),headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"На этом компьютере нет непрерывной истории") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не подтверждены данные по непрерывной истории") from exc


@router.get("/continuity/files/{name}",response_class=FileResponse)
def table(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        data,key=load(HOME)
        path=HOME/key/name
        if checksum(path)!=data["files"][name]:
            raise ValueError("Несовпадение файла")
        return FileResponse(path,filename=name,media_type="text/csv",headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Не подтверждены данные таблицы") from exc
