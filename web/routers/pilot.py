"""М5 показывает уже проверенный снимок. Открытие не запускает расчёты и загрузки."""
import json
import os
from pathlib import Path
import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from backtesting.pilot_input import FIRST, LAST, OUTPUT, SNAPSHOT, VERSION
from market_data.snapshots import digest, encode
from research.m5_protocol import trials
from web.routers.m1 import templates

router = APIRouter(tags=["study"])


def load_report(output):
    key = (output/"published").read_text(encoding="ascii").strip()
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Неверный ключ пилота")
    report = json.loads((output/key/"report.json").read_bytes())
    if (digest(report) != key or report["version"] != VERSION or report["admission"]
            or report["evidence"]["snapshot"] != SNAPSHOT or not report["studied"]):
        raise ValueError("Не подтверждена версия расчёта М5")
    expected = {trial.key for trial in trials()}
    if (set(report["results"]) != expected or report["days"] != 134
            or report["verified"] != len(expected)*report["days"]):
        raise ValueError("В ведомости не все запуски")
    dates = None
    for name, item in report["results"].items():
        current = [row["day"] for row in item["curve"]]
        if (name != item["key"] or len(current) != report["days"] or current != sorted(set(current))
                or current[0] != FIRST or current[-1] != LAST or dates not in (None, current)
                or digest(item["curve"]) != item["metrics"]["daily_proof"]):
            raise ValueError("Не совпала ежедневная ведомость")
        dates = current
    return report


def render(report, *, offline=False):
    static = Path(__file__).resolve().parents[1]/"static"
    return templates.get_template("pilot.html").render(
        report=json.loads(encode(report)), offline=offline, proof=digest(report), extension=not offline,
        css=(static/"portfolio.css").read_text(encoding="utf8"),
        script=(static/"pilot.js").read_text(encoding="utf8"))


@router.get("/pilot",response_class=HTMLResponse)
def pilot() -> HTMLResponse:
    try:
        data = load_report(Path(os.environ.get("INVESTOR_M5_HOME") or OUTPUT))
        return HTMLResponse(render(data),headers={"Cache-Control":"no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(404,"Локальный пилот М5 ещё не собран") from exc
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise HTTPException(503,"Не удалось проверить целостность пилота М5") from exc
