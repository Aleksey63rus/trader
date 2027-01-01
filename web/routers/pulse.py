"""H12. Просмотр защищённого контрольными суммами локального выпуска."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.pulse_config import HOME, PROTOCOL, check
from research.pulse_release import STUDY, VOLUME, MIX
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/pulse", tags=["pulse"])
RELEASE = HOME / "checked"
FILES = {
    "accounts.csv":"Доходность, расходы и просадка",
    "decision.csv":"Условия замены рабочих правил",
    "stress.csv":"Годы и исключение одного эмитента",
    "scope.csv":"Покрытие по кодам",
    "sessions.csv":"Сверка минут с часами",
    "requests.csv":"Источники ISS и контрольные суммы",
    "volume.csv":"Уровни, интервалы, объём и реакция цены",
    "summary.csv":"Охват по фазам пробоя",
    "execution.csv":"Заявки по минутам и часам",
    "signals.csv":"Сроки возврата и источник Price Action",
    "events.csv":"Даты предупреждений и исходы",
    "validation.csv":"Последовательная проверка по годам",
    "quality.csv":"Ошибки и частоты смены тренда",
    "cross.csv":"Объём и смена направления на t+20",
    "choices.csv":"Выбор сопровождения до входа",
    "pairs.csv":"Повтор входов с пятью выходами",
    "matched.csv":"Разница на одинаковых входах",
    "trades.csv":"Сделки контрольных и новых счетов",
    "moves.csv":"История стопов и подтверждений",
    "orders.csv":"Очередь заявок и отказы",
    "equity.csv":"Капитал по дням",
    "subsets.csv":"Состав портфеля и обучение",
    "marginal.csv":"Вклад в доход и просадку",
    "selection.csv":"Состав на следующий год",
    "groups.csv":"Вклад исполненных сделок",
    "omitted.csv":"События без полного горизонта H10"
}


def edition():
    check()
    data,key = read_edition(RELEASE,"pulse-1",47,FILES)
    if (data["protocol"]!=PROTOCOL or data["study"]!=STUDY or data["volume"]!=VOLUME
            or data["mix"]!=MIX or len(data["scores"])!=1410 or len(data["checks"])!=510
            or data["sizes"]["scope.csv"]!=63 or data["sizes"]["pairs.csv"]!=10830
            or data["sizes"]["subsets.csv"]!=682 or len(data["verdict"])!=12):
        raise ValueError("Неполный выпуск H12")
    return data,key


def render(data, offline=False):
    static = ROOT/"web/static"
    return templates.get_template("pulse.html").render(
        data=data, proof=digest(data), files=FILES, offline=offline,
        style="\n".join((static/f).read_text(encoding="utf8") for f in ("transition.css","pulse.css")),
        script=(static/"pulse.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(edition()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нужен локальный выпуск H12") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска H12 не пройдена") from exc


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
