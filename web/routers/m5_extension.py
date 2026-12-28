"""М5. Только подписанные контрольными суммами отчёты разработки и счётчики архива."""
import json
from pathlib import Path
import re
import sqlite3

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from market_data.m5_forward import STORE, status
from market_data.m5_iss import HOME, SYMBOLS, THROUGH
from market_data.snapshots import checksum, digest, encode
from research.m5_expiry import PILOT, VERSION, grid
from web.routers.m1 import templates

router = APIRouter(tags=["study"])
TABLES = {"comparison.csv": "Все показатели", "events.csv": "Операции", "daily.csv": "Балансы",
          "years.csv": "Годы и акции", "history.csv": "Дневная сверка", "opportunities.csv": "Сигналы за 12 лет",
          "corporate.csv": "События", "sources.csv": "Запросы к ISS"}
ERRORS = (ValueError, TypeError, KeyError, OSError, sqlite3.Error, IndexError)


def load(home):
    proof = (home / "published").read_text(encoding="ascii").strip()
    if not re.fullmatch("[0-9a-f]{64}", proof):
        raise ValueError("Некорректная версия отчёта")
    data = json.loads((home / proof / "report.json").read_bytes())
    if (digest(data) != proof or data["version"] != VERSION or data["pilot"] != PILOT
            or data["through"] != THROUGH or data["admission"] is not False
            or set(data["history"]["symbols"]) != set(SYMBOLS)
            or set(data["results"]) != {trial.key for trial, _, _ in grid()}
            or set(data["files"]) != set(TABLES)):
        raise ValueError("Не подтверждена ведомость М5")
    return data, proof


def render(report, proof, progress, *, offline=False):
    if report["protocol"] != progress["plan"]:
        raise ValueError("Архив другого протокола")
    static = Path(__file__).resolve().parents[1] / "static"
    return templates.get_template("m5_extension.html").render(
        report=json.loads(encode(report)), proof=proof, progress=progress, files=TABLES, offline=offline,
        symbols=list(SYMBOLS), seven=not offline, script=(static / "m5_extension.js").read_text(encoding="utf8"),
        css=(static / "portfolio.css").read_text(encoding="utf8"))


@router.get("/m5", response_class=HTMLResponse)
def extension():
    try:
        data, proof = load(HOME)
        progress = status(STORE)
        return HTMLResponse(render(data, proof, progress), headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404, "Локальная ведомость продолжения М5 ещё не собрана") from exc
    except ERRORS as exc:
        raise HTTPException(503, "Проверьте целостность ведомости и архива М5") from exc


@router.get("/m5/export/{name}", response_class=FileResponse)
def export_table(name: str):
    if name not in TABLES:
        raise HTTPException(404, "Неизвестная ведомость")
    try:
        data, proof = load(HOME)
        path = HOME / proof / name
        if checksum(path) != data["files"][name]:
            raise ValueError("Изменён файл")
        return FileResponse(path, filename=name, media_type="text/csv", headers={"Cache-Control": "no-store"})
    except ERRORS as exc:
        raise HTTPException(503, "Не удалось подтвердить файл М5") from exc
