"""Просмотр выпущенной проверки шортов. Без запуска расчётов через HTTP."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import checksum
from research.short_lab_plan import HOME, VERSION
from web.routers.multi import ERRORS, read_edition, render as page

router = APIRouter()
FILES = {
    "summary.csv":"2 474 варианта и 72 проверки", "trades.csv":"Шорты по счетам", "signals.csv":"Сигналы и условия рынка",
    "evidence.csv":"Парные сравнения", "fills.csv":"Исполнения по минутам",
    "orders.csv":"Заявки и отказы", "charges.csv":"Заём, выплаты и обслуживание",
    "investor.csv":"Весь период · Инвестор", "trader.csv":"Весь период · Трейдер",
    "A.csv":"Отрезок А", "B.csv":"Отрезок Б", "index.csv":"С августа 2020", "years.csv":"Годовые старты",
}


def load(home):
    return read_edition(home, VERSION, 2546, FILES)


def render(data, offline=False):
    return page(data, offline, name="short_lab", files=FILES)


@router.get("/short-lab", response_class=HTMLResponse)
def report():
    try:
        return HTMLResponse(render(load(HOME)[0]), headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нет локального выпуска по новому шорту") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка отчёта не пройдена") from exc


@router.get("/short-lab/files/{name}", response_class=FileResponse)
def download(name: str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        data, key = load(HOME)
        path = HOME/key/name
        if checksum(path) != data["files"][name]:
            raise ValueError("Сумма таблицы изменилась")
        return FileResponse(path,filename=name,media_type="text/csv",headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Ошибка сверки таблицы нового шорта") from exc
