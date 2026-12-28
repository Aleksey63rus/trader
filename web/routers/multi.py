"""Чтение локального выпуска М6–М8 без запуска финансовых расчётов."""
import json
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.m5_iss import THROUGH
from market_data.snapshots import ROOT, checksum, digest, encode
from web.routers.m1 import templates

router = APIRouter()
HOME = ROOT/"data/research/m678_20261228"
FILES = {"summary.csv":"Результаты", "calendar.csv":"Сессии TQBR", "selection.csv":"Ежемесячный отбор",
         "pairs.csv":"Пересечения", "context.csv":"Режим IMOEX2", "orders.csv":"Решения и лимиты",
         "trades.csv":"Исполнения", "daily.csv":"Счёт и вклад моделей"}
ERRORS = (OSError,ValueError,KeyError,TypeError,IndexError)


def read_edition(folder,version,count,files):
    key = (folder/"published").read_text(encoding="ascii").strip()
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Выпуск не определён")
    data = json.loads((folder/key/"report.json").read_bytes())
    if (digest(data)!=key or data["version"]!=version or data["through"]!=THROUGH
            or data["admission"] is not False or len(data["results"])!=count or set(data["files"])!=set(files)):
        raise ValueError("Версия отчёта изменилась")
    return data,key


def load(folder):
    return read_edition(folder,"lab-1",213,FILES)


def render(data,offline=False,*,name="multi",files=FILES):
    static = ROOT/"web/static"
    return templates.get_template(name+".html").render(
        report=json.loads(encode(data)),proof=digest(data),files=files,offline=offline,
        css=(static/"portfolio.css").read_text(encoding="utf8"),script=(static/(name+".js")).read_text(encoding="utf8"))


@router.get("/multi",response_class=HTMLResponse)
def multi():
    try:
        data,_ = load(HOME)
        return HTMLResponse(render(data),headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"На этом компьютере нет выпуска М6–М8") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить выпуск М6–М8") from exc


@router.get("/multi/files/{name}",response_class=FileResponse)
def download(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        data,key = load(HOME)
        file = HOME/key/name
        if checksum(file)!=data["files"][name]:
            raise ValueError("Изменилась таблица")
        return FileResponse(file,filename=name,media_type="text/csv",headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Ошибка проверки таблицы") from exc
