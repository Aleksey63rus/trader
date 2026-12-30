"""H8. Версионные результаты и выгрузка проверки структурных стопов."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.structure_data import HOME, PROTOCOL
from trend_models.structure import MODELS
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/structure", tags=["structure"])
RELEASE = HOME / "checked"
FILES = {
    "accounts.csv":"Счета","groups.csv":"Вклад стратегий","signals.csv":"Признаки и очередь",
    "decisions.csv":"Решения и отказы","positions.csv":"Сделки портфелей","levels.csv":"Изменения SL",
    "ledger.csv":"Остатки по датам","equity.csv":"Капитал по дням","pairs.csv":"Равные входы",
    "bench.csv":"Ориентиры","hold.csv":"Сделки удержания","payout.csv":"Права в корзинах",
    "corrections.csv":"Уточнения выплат","breakout.csv":"День и неделя","stops.csv":"Переносы по фракталам",
    "comparison.csv":"Сравнение выходов","gazp.csv":"GAZP по дням","baseline.csv":"Сверка H7"
}


def edition():
    data,key = read_edition(RELEASE,"structure-1",len(MODELS),FILES)
    if (data["protocol"]!=PROTOCOL or len(data["accounts"])!=368 or len(data["bench"])!=60
            or len(data["curves"])!=368 or data["sizes"]["breakout.csv"]!=1088
            or data["sizes"]["signals.csv"]!=5858):
        raise ValueError("Неполный выпуск H8")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("structure.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("horizon.css","structure.css")),
        script=(static/"structure.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H8") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H8 не пройдена") from exc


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
