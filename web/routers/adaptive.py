"""H5-A. Только проверенная историческая выборка, без брокерских операций."""
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse,HTMLResponse
from market_data.snapshots import ROOT,checksum,digest
from research.adaptive_data import HOME,PROTOCOL
from web.routers.m1 import templates
from web.routers.multi import ERRORS,read_edition

router=APIRouter(prefix="/adaptive",tags=["adaptive"])
RELEASE=HOME/"checked"
FILES={
    "methods.csv":"Справочник методов","accounts.csv":"Результаты и риск","features.csv":"Признаки до сделки",
    "paths.csv":"Все сценарии","decisions.csv":"Отложенные решения","equity.csv":"Капитал",
    "components.csv":"Роль первого стопа","walk.csv":"Проверка по годам","effects.csv":"Вклад признаков",
    "regime.csv":"Рыночные условия","tickers.csv":"Исключение акций",
}


def edition():
    report,key=read_edition(RELEASE,"adaptive-1",76,FILES)
    if report["protocol"]!=PROTOCOL or len(report["choices"])!=592 or len(report["labels"])!=69:
        raise ValueError("Неполный выпуск H5-A")
    return report,key


def render(data,offline=False):
    static=ROOT/"web/static"
    return templates.get_template("adaptive.html").render(meta=data,files=FILES,offline=offline,
            proof=digest(data),style="\n".join((static/n).read_text(encoding="utf8")
            for n in ("horizon.css","protect.css")),script=(static/"adaptive.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as error:
        raise HTTPException(404,"Нужен локальный выпуск H5-A") from error
    except ERRORS as error:
        raise HTTPException(503,"Ошибка проверки выпуска") from error


@router.get("/files/{name}",response_class=FileResponse)
def download(name:str,version:str):
    try:
        report,key=edition()
        if name not in FILES:
            raise HTTPException(404,"Нет файла")
        if version!=key:
            raise HTTPException(409,"Обновите страницу")
        path=RELEASE/key/name
        if checksum(path)!=report["files"][name]:
            raise ValueError("Файл изменён")
        return FileResponse(path,filename=name,media_type="text/csv")
    except ERRORS as error:
        raise HTTPException(503,"Не удалось проверить файл") from error
