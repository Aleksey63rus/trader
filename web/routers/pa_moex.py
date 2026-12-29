"""Просмотр локальной проверки PA-RU-1. Без записи и пересчёта счетов."""
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.snapshots import ROOT, checksum, digest
from research.pa_moex import HOME, VERSION, SOURCE, HOURS, PROTOCOL, grid
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/pa-moex", tags=["price-action"])
FILES = {
    "summary.csv":"360 расчётов", "zones.csv":"745 окон и уровни", "exits.csv":"Досрочные выходы",
    "conditions.csv":"Сдвиг и отмены", "trades.csv":"Сделки обеих сторон",
    "daily.csv":"Капитал по дням", "hours.csv":"Качество 1Ч", "alerts.csv":"Сигналы 2Ч–8Ч",
}
HEADERS = {"Cache-Control":"no-store"}
HOLD = "cd8309975682b50e46fa9c3d0b556d5a68e01763383d0b2bc741d49a3ac3eb6d"
HOLD_CSV = "b9f5ec63cd8bd0379453da142f7548bea25309930f99d8ec7efc196b17125dd8"
CHECK = "cc4b094cf6daa04e855635b12ffffb718888d20227f5399f0a2573d090e66ab7"
CHECK_JSON = "86ca699470041bbfef7a04fc61dd5b6c00db393e7ddf420e6abe2663bcfa9055"
EXTRA = {
    "hold.csv":(HOLD,HOLD_CSV,"Удержание"),
    "intraday.csv":(CHECK,"03b112d67b98f6493cabdd067e9df66dcce7e6a64eae6d20640d85ca71605ef3","Проверка 2Ч–8Ч и перенос"),
}


def extra_table(home,name):
    folder, expected, _ = EXTRA[name]
    path = home/folder/("hours.csv" if name=="intraday.csv" else name)
    if checksum(path)!=expected:
        raise ValueError("Изменилось дополнение к PA-RU-1")
    return path


def load(home):
    report, key = read_edition(home,VERSION,360,FILES)
    if (report["source"]!=SOURCE or report["hours"]!=HOURS or report["protocol"]!=PROTOCOL
            or set(report["results"])!={x.key for x in grid()}):
        raise ValueError("Изменились исходные данные или состав проверки")
    return report,key


def render(report,offline=False):
    passive = json.loads((HOME/HOLD/"hold.json").read_bytes())
    if digest(passive)!=HOLD or passive["source"]!=report["source"]:
        raise ValueError("Изменилось сравнение с удержанием")
    check = json.loads((HOME/CHECK/"study.json").read_bytes())
    if digest(check)!=CHECK_JSON or check["admission"] is not False:
        raise ValueError("Изменилась проверка интервалов")
    return templates.get_template("pa_moex.html").render(
        report=dict(report,hold=passive["results"],supplement=check["results"]), proof=digest(report), offline=offline,
        files={**FILES,**{k:v[2] for k,v in EXTRA.items()}},
        script=(ROOT/"web/static/pa_moex.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def report():
    try:
        return HTMLResponse(render(load(HOME)[0]),headers=HEADERS)
    except FileNotFoundError as exc:
        raise HTTPException(404,"Нет локального выпуска PA-RU-1") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Проверка выпуска PA-RU-1 не пройдена") from exc


@router.get("/files/{name}", response_class=FileResponse)
def download(name: str):
    if name not in FILES and name not in EXTRA:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        data,key = load(HOME)
        path = extra_table(HOME,name) if name in EXTRA else HOME/key/name
        if name in FILES and checksum(path)!=data["files"][name]:
            raise ValueError("Сумма файла изменилась")
        return FileResponse(path,filename=name,media_type="text/csv",headers=HEADERS)
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось сверить таблицу PA-RU-1") from exc
