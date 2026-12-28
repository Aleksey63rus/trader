"""Объединение стратегий. Доступ только к проверенной локальной ведомости."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import checksum
from research.blend_plan import HOME, VERSION
from web.routers.multi import ERRORS, read_edition, render as page

router = APIRouter(prefix="/blend",tags=["М6–М8"])
FILES = {"summary.csv":"Все расчёты", "years.csv":"Динамика по годам", "value.csv":"Вклад семейств",
         "missed.csv":"Сопоставление входов", "orders.csv":"Сигналы и ограничения",
         "fills.csv":"Исполнения по минутам", "daily.csv":"Ежедневные балансы",
         "tests.csv":"Парные сравнения", "impact.csv":"Проверки устойчивости",
         "overlap.csv":"Совпадение позиций", "rank.csv":"Отбор по силе", "index.csv":"Контекст IMOEX2"}


def load(home):
    data,key = read_edition(home,VERSION,468,FILES)
    if len(data["tests"])!=90 or data["maps"]!=0 or not data["secondary"]["registration"]:
        raise ValueError("Отсутствуют контрольные сравнения")
    return data,key


def render(data,offline=False):
    return page(data,offline,name="blend",files=FILES)


@router.get("",response_class=HTMLResponse)
def report():
    try:
        return HTMLResponse(render(load(HOME)[0]),headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"На этом компьютере нет выпуска М6–М8") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не подтверждены результаты проверки объединений") from exc


@router.get("/files/{name}",response_class=FileResponse)
def export(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой выгрузки")
    try:
        data,key=load(HOME)
        path=HOME/key/name
        if checksum(path)!=data["files"][name]:
            raise ValueError("Содержимое изменилось")
        return FileResponse(path,filename=name,media_type="text/csv",headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"Не найден локальный файл") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка таблицы не пройдена") from exc
