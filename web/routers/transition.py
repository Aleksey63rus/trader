"""H11. Просмотр защищённого контрольными суммами локального выпуска."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.transition_config import HOME, PROTOCOL, check
from research.transition_check import STUDY, MINUTES
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/transition", tags=["transition"])
RELEASE = HOME / "checked"
FILES = {
    "accounts.csv":"Доход, риск и расходы 1 300 счетов",
    "verdict.csv":"Восемь проверок замены H7 и H9",
    "stress.csv":"Проверки по годам и без одного эмитента",
    "groups.csv":"Вклад стратегий по сторонам",
    "plans.csv":"Карточки, признаки и запас хода",
    "history.csv":"Дневные состояния и время доступности",
    "coverage.csv":"Полнота часового архива",
    "returns.csv":"Этапы ложного пробоя и последующие исходы",
    "tests.csv":"Повторные тесты и источник PA",
    "observations.csv":"819 непересекающихся наблюдений",
    "minutes.csv":"Минуты подходов OZON и исходная база объёма",
    "tape.csv":"Сверка 64 сессий OZON",
    "requests.csv":"Страницы минут ISS для уточнения",
    "positions.csv":"Сделки общих счетов на тарифе «Инвестор»",
    "stops.csv":"Первый стоп, подтверждение и переносы",
    "orders.csv":"Очередь и отказы ключевых вариантов",
    "equity.csv":"Капитал по дням",
    "matched.csv":"Одинаковые входы по правилам выхода",
    "pairs.csv":"Повтор каждого входа с девятью выходами",
    "turns.csv":"Закрытия и перевороты",
    "excluded.csv":"Нет полного окна в архиве H10"
}


def edition():
    check()
    data,key = read_edition(RELEASE,"transition-1",44,FILES)
    if (data["protocol"]!=PROTOCOL or data["study"]!=STUDY or data["minute_key"]!=MINUTES
            or len(data["scores"])!=1300 or data["sizes"]["plans.csv"]!=13477
            or data["sizes"]["observations.csv"]!=819 or len(data["verified"])!=96
            or data["sizes"]["pairs.csv"]!=19494 or len(data["verdict"])!=8):
        raise ValueError("Неполный выпуск H11")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("transition.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("transition.css",)),
        script=(static/"transition.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H11") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H11 не пройдена") from exc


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
