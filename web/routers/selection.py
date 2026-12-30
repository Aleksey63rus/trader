"""H7. Версионные результаты и локальная проверка независимых дней."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.selection_data import HOME, PROTOCOL
from research.selection_forward import status
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/selection", tags=["selection"])
RELEASE = HOME / "checked"
FILES = {
    "accounts.csv":"Сводка счетов","queue.csv":"Признаки и баллы","choices.csv":"Конкуренция за места H6",
    "paired.csv":"Парные проверки","outcomes.csv":"Исходы входов H6","alerts.csv":"Первый откат",
    "events.csv":"Проверки разворота","regimes.csv":"Стратегии и рынок","orders.csv":"Очередь и исполнение",
    "positions.csv":"Сделки","balances.csv":"Остатки и отрасли","equity.csv":"Капитал",
    "bridge.csv":"Переход H6 → H7","stress.csv":"Сценарии 2022","settlement.csv":"Расчёты после паузы",
    "removed.csv":"Без одной бумаги","random.csv":"Случайные очереди","tests.csv":"Условия проверки"
}


def edition():
    data,key = read_edition(RELEASE,"selection-1",40,FILES)
    if (data["protocol"]!=PROTOCOL or len(data["accounts"])!=480 or len(data["curves"])!=480
            or len(data["picks"])!=730 or data["sizes"]["outcomes.csv"]!=13581):
        raise ValueError("Неполный выпуск H7")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    try:
        forward = status()
    except ERRORS:
        forward = dict(enabled=False,failed=True)
    return templates.get_template("selection.html").render(
        data=data, proof=digest(data), files=FILES, forward=forward, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("horizon.css","selection.css")),
        script=(static/"selection.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H7") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H7 не пройдена") from exc


@router.get("/forward")
def forward():
    try:
        return status()
    except ERRORS as exc:
        raise HTTPException(503,"Нарушена проверка журнала H7") from exc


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
