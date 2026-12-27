"""Экран и локальное API журнала М2. Демонстрационные данные изолированы."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader

from market_data.snapshots import now
from scenario_journal import copies, ledger
from scenario_journal.contracts import Command, Key
from scenario_journal.store import list_entries
from scenario_journal.workflow import Conflict
from web.routers.m1 import home as m1_home
from web.routers.replay_journal import journal_path

WEB = Path(__file__).resolve().parents[1]
templates = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=True)
templates.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "allow_nan": False}
Space = Literal["work", "example"]


def local_request(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if request.method == "POST":
        origin = request.headers.get("origin")
        if (request.headers.get("x-investor-journal") != "m2"
                or (origin and urlsplit(origin).netloc != request.headers.get("host"))):
            raise HTTPException(403, "Сохранение доступно со страницы журнала")


router = APIRouter(tags=["journal"], dependencies=[Depends(local_request)])


def path_for(space: Space) -> Path:
    home = Path(os.environ.get("INVESTOR_M2_HOME") or ledger.DEFAULT_HOME)
    return home / ("book.sqlite" if space == "work" else "example.sqlite")


Book = Annotated[Path, Depends(path_for)]


@contextmanager
def checked():
    try:
        yield
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ledger.Damaged, OSError, sqlite3.Error, TypeError) as exc:
        raise HTTPException(503, "Не удалось проверить журнал, копию или источник. Данные не заменены.") from exc
    except KeyError as exc:
        raise HTTPException(404, "Запись отсутствует в выбранном журнале") from exc
    except LookupError as exc:
        raise HTTPException(409, "Нет доступного снимка М1 для этой даты") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def render(offline=None):
    assets = {}
    if offline is not None:
        for ext in ("css", "js"):
            assets[ext] = (WEB / "static" / ("journal." + ext)).read_text(encoding="utf8")
    return templates.get_template("journal.html").render(offline=offline, assets=assets)


@router.get("/journal", response_class=HTMLResponse)
def page() -> HTMLResponse:
    return HTMLResponse(render(), headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})


@router.get("/api/m2/archive/{symbol}")
def archive(symbol: Literal["SBER", "GAZP", "IMOEX2"]) -> dict:
    with checked():
        return {"entries": list_entries(journal_path(), symbol, limit=-1)}


@router.get("/api/m2/{space}/streams")
def streams(path: Book) -> dict:
    with checked():
        return {"items": ledger.catalog(path), "now": now().isoformat()}


@router.get("/api/m2/{space}/streams/{stream}")
def detail(path: Book, stream: Key, through: Key | None = None) -> dict:
    with checked():
        return ledger.history(path, stream, through=through)


@router.post("/api/m2/{space}/events")
def append(path: Book, command: Command) -> dict:
    with checked():
        return ledger.submit(path, command, home=m1_home())


@router.get("/api/m2/{space}/backups")
def backup_list(path: Book) -> dict:
    return {"files": copies.copies(path)}


@router.post("/api/m2/{space}/backups")
def create_backup(path: Book) -> dict:
    if not path.is_file():
        raise HTTPException(409, "В этом журнале пока нет записей")
    with checked():
        return copies.backup(path)


@router.post("/api/m2/{space}/restore/{name}")
def restore_copy(path: Book, name: str) -> dict:
    with checked():
        return copies.restore(path, name)
