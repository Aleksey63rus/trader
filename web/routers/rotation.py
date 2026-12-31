"""H10. Проверенный локальный выпуск по структуре тренда и разворотам."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.rotation_config import HOME,PROTOCOL,STUDY
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/rotation", tags=["rotation"])
RELEASE = HOME / "checked"
FILES = {
    "mix.csv":"Составы портфеля","omissions.csv":"Вклад каждой стратегии",
    "variants.csv":"Тренд и разворот","turns.csv":"Проверка переворотов",
    "cases.csv":"События ZigZag","timing.csv":"Срок возврата","excluded.csv":"Незавершённые окна",
    "tags.csv":"Сигналы H9 и PA","ozon.csv":"Свечи OZON","minute.csv":"Два коридора OZON",
    "positions.csv":"Исполненные сделки","orders.csv":"Очередь и отказы","stops.csv":"Первый SL и переносы",
    "equity.csv":"Капитал по дням","stress.csv":"Без AGRO и FIVE","strata.csv":"Направление и PA",
    "draws.csv":"Случайные выборки","issuers.csv":"Без одного эмитента"
}


def edition():
    data,key = read_edition(RELEASE,"rotation-1",27,FILES)
    if (data["protocol"]!=PROTOCOL or data["study"]!=STUDY or len(data["scores"])!=270
            or len(data["mix"])!=384 or data["sizes"]["cases.csv"]!=6311
            or len(data["ozon"])!=171 or len(data["examples"])!=2
            or data["sizes"]["draws.csv"]!=400 or len(data["turns"])!=3198):
        raise ValueError("Неполный выпуск H10")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("rotation.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("horizon.css","rotation.css")),
        script=(static/"rotation.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H10") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H10 не пройдена") from exc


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
