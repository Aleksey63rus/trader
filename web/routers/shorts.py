"""Отчёт по коротким продажам. HTTP-запросы не меняют состояние портфеля."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import checksum
from research.short_plan import HOME, VERSION
from web.routers.multi import ERRORS, read_edition, render as page

router = APIRouter()
FILES = {"summary.csv": "Все 2 496 расчётов", "shorts.csv": "Короткие позиции",
         "fills.csv": "Покупки и продажи по минутам", "orders.csv": "Заявки и отказы",
         "costs.csv": "Заём, дивиденды и обслуживание",
         "daily.csv": "По дням за весь период", "halves.csv": "По дням за периоды А и Б",
         "years.csv": "По дням в отдельных годах"}


def load(home):
    return read_edition(home, VERSION, 2496, FILES)


def render(data, offline=False):
    return page(data, offline, name="shorts", files=FILES)


@router.get("/shorts", response_class=HTMLResponse)
def report():
    try:
        return HTMLResponse(render(load(HOME)[0]), headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404, "На компьютере нет выпуска по шортам") from exc
    except ERRORS as exc:
        raise HTTPException(503, "Ошибка сверки выпуска по шортам") from exc


@router.get("/shorts/files/{name}", response_class=FileResponse)
def download(name: str):
    if name not in FILES:
        raise HTTPException(404, "Нет такой таблицы")
    try:
        data, key = load(HOME)
        path = HOME/key/name
        if checksum(path) != data["files"][name]:
            raise ValueError("Ошибка сверки CSV")
        return FileResponse(path, filename=name, media_type="text/csv", headers={"Cache-Control": "no-store"})
    except ERRORS as exc:
        raise HTTPException(503, "Не подтверждён файл по шортам") from exc
