"""Отдельная страница финансового опыта М5. Доступны только статические результаты разработки."""
import json
from pathlib import Path
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.m5_depth import HOME, SYMBOLS, THROUGH
from market_data.snapshots import checksum, digest, encode
from web.routers.m1 import templates

router = APIRouter(tags=["study"])
FILES = {"summary.csv":"470 расчётов", "trades.csv":"Все исполнения", "exceptions.csv":"Проверка объёма",
         "daily.csv":"Остатки по дням", "events.csv":"Решения и права", "dividends.csv":"Реестры выплат",
         "terms.csv":"Лоты и шаги", "liquidity.csv":"Объём по дням","limits.csv":"Сверка оценок"}
ERRORS = (ValueError,TypeError,KeyError,IndexError,OSError)


def load(folder):
    proof = (folder/"published").read_text(encoding="ascii").strip()
    if not re.fullmatch("[0-9a-f]{64}",proof):
        raise ValueError("Неверный номер выпуска")
    report = json.loads((folder/proof/"report.json").read_bytes())
    if (digest(report)!=proof or report["admission"] is not False or report["version"]!="seven-1"
            or report["through"]!=THROUGH or len(report["results"])!=470 or set(report["files"])!=set(FILES)
            or report["symbols"]!=list(SYMBOLS)):
        raise ValueError("Изменена ведомость М5")
    return report,proof


def render(report, offline=False):
    static = Path(__file__).resolve().parents[1]/"static"
    return templates.get_template("seven.html").render(
        report=json.loads(encode(report)), offline=offline, files=FILES, proof=digest(report),
        css=(static/"portfolio.css").read_text(encoding="utf8"),script=(static/"seven.js").read_text(encoding="utf8"))


@router.get("/m5/seven",response_class=HTMLResponse)
def seven():
    try:
        data,_ = load(HOME)
        return HTMLResponse(render(data),headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"На этом компьютере нет отчёта по семи бумагам") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось проверить отчёт М5") from exc


@router.get("/m5/seven/files/{name}",response_class=FileResponse)
def download(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        report,proof = load(HOME)
        path = HOME/proof/name
        if checksum(path)!=report["files"][name]:
            raise ValueError("Изменён файл")
        return FileResponse(path,filename=name,media_type="text/csv",headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Не подтверждена ведомость") from exc
