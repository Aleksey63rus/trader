"""H13. Просмотр защищённого контрольными суммами локального выпуска."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.replay_config import HOME, PROTOCOL, check
from research.replay_release import PRIMARY, EXTRA
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/replay", tags=["replay"])
RELEASE = HOME / "checked"
FILES = {
    "after.csv":"Пять закрытий после выхода и отданный ход",
    "accounts.csv": "Счета и расходы",
    "decision.csv": "Сравнение с покупками PA и без",
    "orders.csv": "Решения и отказы",
    "entries.csv": "Те же заявки на 1Ч и 1М",
    "trades.csv": "Сделки, MFE и превышение риска",
    "moves.csv": "Все изменения защиты",
    "fills.csv": "Фактические части модельных выходов",
    "equity.csv": "Ежедневный капитал",
    "pairs.csv": "Четыре выхода на равных входах",
    "paired.csv": "Итоги по группам входов",
    "levels.csv": "Фильтры на 431 возврате",
    "warnings.csv": "Признаки на дате предупреждения",
    "turns.csv": "Закрытия и попытки переворота",
    "validation.csv": "Подтверждения на двадцатой сессии",
    "waiting.csv": "Дополнительные окна входа",
    "waiting_trades.csv": "Сделки с ожиданием",
    "fresh.csv": "Новые дневные наблюдения",
    "sessions.csv": "Детализация по сессиям",
    "requests.csv": "Источники ISS и отпечатки",
    "omitted.csv": "Пропуски архивной панели H10",
    "controls.csv": "Проверки H12 и H13",
    "detail.csv": "Сверка с полными минутами"
}


def edition():
    check()
    data,key = read_edition(RELEASE,"replay-1",19,FILES)
    if (data["protocol"]!=PROTOCOL or data["study"]!=PRIMARY or data["extra"]!=EXTRA
            or len(data["scores"])!=564 or len(data["waiting"])!=72 or len(data["decision"])!=8
            or data["sizes"]["pairs.csv"]!=12172 or data["sizes"]["levels.csv"]!=431
            or data["sizes"]["controls.csv"]!=54 or len(data["trades"])!=207
            or len(data["after"])!=207 or data["sizes"]["after.csv"]!=3043):
        raise ValueError("Неполный выпуск H13")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("replay.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("transition.css","replay.css")),
        script=(static/"replay.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H13") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H13 не пройдена") from exc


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
