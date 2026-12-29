"""Проверяемая локальная публикация H3. Только чтение."""
import json
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from market_data.snapshots import ROOT, checksum, digest
from research.fractal_study import HOME, PROTOCOL, VERSION
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition

router = APIRouter(prefix="/fractals",tags=["fractals"])
RELEASE = HOME/"checked"
FILES = {
    "accounts.csv":"Семь акций", "positions.csv":"Сделки и ход цены", "changes.csv":"Переносы и развороты",
    "fixed.csv":"Одинаковые входы", "frames.csv":"Границы свечей",
    "members.csv":"Смена состава", "wide.csv":"Счета тридцатки", "wide_trades.csv":"Позиции тридцатки",
    "wide_changes.csv":"Стопы тридцатки", "exceptions.csv":"Замечания к данным", "hours.csv":"Архив часов",
    "notices.csv":"Ограничения исполнения", "splits.csv":"Пересчёт при дроблении",
}


def load():
    report,key = read_edition(RELEASE,VERSION,322,FILES)
    if report["protocol"]!=PROTOCOL or len(report["wide"])!=100 or len(report["positions"])!=28:
        raise ValueError("Выпуск не полон")
    return report,key


def render(report,offline=False):
    assets = ROOT/"web/static"
    return templates.get_template("fractals.html").render(
        report=report,proof=digest(report),files=FILES,offline=offline,
        style=(assets/"horizon.css").read_text(encoding="utf8"),
        script=(assets/"fractals.js").read_text(encoding="utf8"))


@router.get("",response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load()[0]))
    except FileNotFoundError as exc:
        raise HTTPException(404,"Подготовьте локальный выпуск H3") from exc
    except ERRORS as exc:
        raise HTTPException(503,"Не удалось подтвердить выпуск H3") from exc


@router.get("/files/{name}",response_class=FileResponse)
def table(name:str):
    if name not in FILES:
        raise HTTPException(404,"Нет такой таблицы")
    try:
        report,key = load()
        path = RELEASE/key/name
        if checksum(path)!=report["files"][name]:
            raise ValueError("Изменена таблица")
        return FileResponse(path,media_type="text/csv",filename=name)
    except ERRORS as exc:
        raise HTTPException(503,"Сверьте контрольные суммы H3") from exc


@router.get("/paper")
def observed():
    try:
        from research.fractal_paper import status
        return JSONResponse(status(),headers={"Cache-Control":"no-store"})
    except ERRORS as exc:
        raise HTTPException(503,"Проверьте журнал виртуальных счетов") from exc


def review():
    folder = HOME/"review"
    key = (folder/"published").read_text(encoding="ascii")
    if not re.fullmatch("[a-f0-9]{64}",key):
        raise ValueError("Неверная ссылка на журнал")
    data = json.loads((folder/key/"review.json").read_bytes())
    if digest(data)!=key:
        raise ValueError("Расхождение журнала")
    return folder/key, data


@router.get("/sber",response_class=HTMLResponse)
def sber(code:str="T097"):
    try:
        root,data = review()
        selected = next((q for q in data["groups"] if q["id"]==code),None)
        if not selected:
            raise HTTPException(404,"Неизвестный расчёт")
        trades = [q for q in data["rows"] if q["id"].startswith(code+"-")]
        examples = {q["id"]:q for q in trades if q["id"] in selected["sample"]}
        return templates.get_template("sber_review.html").render(
            style=(ROOT/"web/static/horizon.css").read_text(encoding="utf8"),trades=trades,
            selected=selected,groups=data["groups"],seed=data["seed"],examples=examples,
            version=root.name, excel=(root/"excel.json").is_file())
    except ERRORS as exc:
        raise HTTPException(503,"Проверьте локальный журнал SBER") from exc


@router.get("/sber/files/{name}",response_class=FileResponse)
def sber_export(name:str):
    if name not in ("sber.csv","seven.csv","stops.csv","Investor_SBER.xlsx"):
        raise HTTPException(404,"Нет такого файла")
    try:
        root,_ = review()
        if name.endswith(".xlsx"):
            meta = json.loads((root/"excel.json").read_bytes())
            if meta["report"]!=root.name:
                raise ValueError("Другая выборка")
            expected = meta["sha256"]
        else:
            expected = json.loads((root/"files.json").read_bytes())[name]
        if checksum(root/name)!=expected:
            raise ValueError("Файл изменён")
        return FileResponse(root/name,filename=name)
    except ERRORS as exc:
        raise HTTPException(503,"Проверьте выгрузку SBER") from exc
