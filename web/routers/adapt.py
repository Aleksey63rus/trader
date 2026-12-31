"""H9. Версионные результаты и выгрузка адаптивного управления выходом."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.adapt_config import HOME, PROTOCOL, EXTRA
from backtesting.adapt import MODELS
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/adapt", tags=["adapt"])
RELEASE = HOME / "checked"
FILES = {
    "accounts.csv":"Счета и риск","stress.csv":"По годам и без PLZL","bench.csv":"Рыночные ориентиры",
    "tests.csv":"Условия замены","plans.csv":"Решения до входа","excluded.csv":"Отказы в парном опыте",
    "alternatives.csv":"16 исходов на вход","pairs.csv":"Средние по стратегиям","blocks.csv":"Квартальные блоки",
    "issuers.csv":"Без эмитента","bridge.csv":"Влияние пятой стратегии","signals.csv":"Ложные пробои",
    "minute.csv":"Минутные исходы","fractal.csv":"Переносы на минутах","filters.csv":"Фильтры возврата",
    "groups.csv":"Вклад стратегий","orders.csv":"Решения очереди","positions.csv":"Сделки портфелей",
    "stops.csv":"Изменения SL","balances.csv":"Деньги и риск","equity.csv":"Капитал по датам"
}


def edition():
    data,key = read_edition(RELEASE,"adapt-1",len(MODELS)+len(EXTRA),FILES)
    if (data["protocol"]!=PROTOCOL or len(data["accounts"])!=422 or len(data["bench"])!=60
            or len(data["curves"])!=422 or data["sizes"]["alternatives.csv"]!=26192
            or data["sizes"]["signals.csv"]!=1401 or data["sizes"]["plans.csv"]!=5858):
        raise ValueError("Неполный выпуск H9")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("adapt.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("horizon.css","adapt.css")),
        script=(static/"adapt.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H9") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H9 не пройдена") from exc


@router.get("/files/{name}",response_class=FileResponse)
def download(name:str, version:str):
    try:
        data,key = edition()
        if name not in FILES:
            raise HTTPException(404,"Нет файла")
        if key!=version:
            raise HTTPException(409,"Обновите страницу")
        path = RELEASE/key/name
        if checksum(path)!=data["files"][name]:
            raise ValueError("Изменён файл")
        return FileResponse(path,filename=name,media_type="text/csv")
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выгрузки не пройдена") from exc
