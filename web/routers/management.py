"""H6. Версионные результаты и локальная проверка независимых дней."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.management_data import HOME, PROTOCOL
from research.management_forward import status
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/management", tags=["management"])
RELEASE = HOME / "checked"
FILES = {
    "methods.csv":"Правила и метрики","signals.csv":"Сопоставимые входы","outcomes.csv":"Исходы на одном входе",
    "decisions.csv":"Решения сопровождения","protection.csv":"Действующие стопы","phases.csv":"Состояния хода",
    "sensitivity.csv":"Замена компонента","windows.csv":"Периоды и стороны","symbols.csv":"Исключение бумаг",
    "accounts.csv":"Счета","orders.csv":"Входы и отказы","positions.csv":"Закрытия счетов",
    "balances.csv":"Остатки по дням","equity.csv":"Капитал всех счетов",
}


def edition():
    data,key = read_edition(RELEASE,"management-1",12,FILES)
    if (data["protocol"]!=PROTOCOL or len(data["accounts"])!=204
            or len(data["picks"])!=592 or data["sizes"]["outcomes.csv"]!=17191):
        raise ValueError("Неполный выпуск H6")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    try:
        forward = status()
    except ERRORS:
        forward = dict(enabled=False,failed=True)
    return templates.get_template("management.html").render(
        data=data, proof=digest(data), files=FILES, forward=forward, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("horizon.css","management.css")),
        script=(static/"management.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H6") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H6 не пройдена") from exc


@router.get("/forward")
def forward():
    try:
        return status()
    except ERRORS as exc:
        raise HTTPException(503,"Нарушена проверка журнала H6") from exc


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
