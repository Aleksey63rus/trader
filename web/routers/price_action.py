"""PA-1. Только чтение выпуска и свечей одной уже сохранённой карты."""
from contextlib import closing
import sqlite3
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from analysis.wavebook import ledger
from analysis.wavebook.logic import FRAMES
from market_data.snapshots import ROOT, checksum, digest, readonly
from research.price_action import HOME, FILES, PROTOCOL, SOURCE, NAMES
from research.price_action_check import breakdown
from trend_models.price_action import VERSION, GUIDE, WARMUP, candles, edge, features, patterns, titles
from trend_models.pa_levels import match
from web.routers.m1 import templates
from web.routers.multi import ERRORS, read_edition
from web.routers.wavebook import db

router = APIRouter(prefix="/price-action", tags=["price-action"])
HEADERS = {"Cache-Control": "no-store"}


def load(home):
    report, key = read_edition(home, VERSION, len(NAMES), FILES)
    if (report["source"] != SOURCE or report["protocol"] != PROTOCOL or set(report["results"]) != set(NAMES)):
        raise ValueError("Срез или протокол изменился")
    return report, key


def render(report, offline=False):
    return templates.get_template("price_action.html").render(
        r=report, proof=digest(report), extra=breakdown(report), offline=offline, guide=GUIDE, files=FILES,
        script=(ROOT/"web/static/price_action.js").read_text(encoding="utf8"))


@router.get("", response_class=HTMLResponse)
def page():
    try:
        return HTMLResponse(render(load(HOME)[0]), headers=HEADERS)
    except FileNotFoundError as exc:
        raise HTTPException(404, "На этом компьютере нет выпуска PA-1") from exc
    except ERRORS as exc:
        raise HTTPException(503, "Не удалось сверить выпуск PA-1") from exc


@router.get("/files/{name}", response_class=FileResponse)
def download(name: str):
    if name not in FILES:
        raise HTTPException(404, "Нет такой таблицы")
    try:
        data, key = load(HOME)
        path = HOME/key/name
        if checksum(path) != data["files"][name]:
            raise ValueError("Сумма файла изменилась")
        return FileResponse(path, filename=name, media_type="text/csv", headers=HEADERS)
    except ERRORS as exc:
        raise HTTPException(503, "Не удалось сверить таблицу PA-1") from exc


def leg(bars, e, point, observation):
    """Незавершённый участок после последней опоры. Степень волны из цены не выводим."""
    if e+1 >= len(bars):
        return {"reason":"После опоры ещё нет закрытых свечей."}
    down = point["kind"] == "HIGH"
    tail = bars[e+1:]
    if (any(x.high > bars[e].high for x in tail) if down else any(x.low < bars[e].low for x in tail)):
        return {"reason":"Цена уже прошла за опору. Сначала проверьте альтернативный счёт."}
    prices = [x.low if down else x.high for x in tail]
    extreme = min(prices) if down else max(prices)
    if prices.count(extreme) > 1:
        return {"reason":"Крайняя цена участка повторилась. Единственной точки разворота нет."}
    j = e + 1 + prices.index(extreme)
    if j < WARMUP:
        return {"reason":"В записи недостаточно свечей перед экстремумом участка."}
    side = 1 if down else -1
    candidate = edge(bars, j) == side
    state = observation(j+1) if j+1 < len(bars) and candidate else None
    return dict(extreme=float(extreme), side=side, date=bars[j].time, age=len(bars)-1-j,
                candidate=candidate, state=state, known=bool(state and point["confirmedBar"] <= state["time"]))


def inspect(layer):
    """Карта хранит метки свечей, не историческое время получения каждой фигуры."""
    if layer["bad"]:
        return {"reason":"Проверка остановлена из-за ограничений данных на этом интервале."}
    bars = candles(layer["candles"])
    left = layer["left"]
    if len(bars) + left != layer["bars"] or not bars or bars[-1].time != layer["last"]:
        raise ValueError("Повреждён ряд карты")
    if len(bars) < WARMUP+2:
        return {"reason":"Для проверки нужны минимум 17 закрытых свечей."}

    def observation(t):
        note = features(bars, t)
        if not note:
            return None
        return dict(time=bars[t].time, pivot=bars[t-1].time, index=left+t, extreme=float(note["extreme"]),
                    has_history=t>=121, zone=match(bars,t-1,note["side"]),
                    side=note["side"], pa=note["pa"], simple=note["simple"], conflict=bool(note["oppose"]),
                    wait=note["wait"], marks=titles(patterns(bars, t-1)), following=titles(patterns(bars, t)))

    last = len(bars)-1
    recent = []
    for t in range(last, max(WARMUP, last-100), -1):
        row = observation(t)
        if row and row["pa"]:
            recent.append(row)
    anchors, legs = {}, {}
    for m in layer["models"] + layer["alternatives"]:
        p = m["points"][-1]
        e = p["index"] - left
        if not 0 <= e < len(bars) or p["time"] != bars[e].time:
            raise ValueError("Не совпадает время опоры")
        side = -1 if p["kind"] == "HIGH" else 1
        if float(bars[e].high if side == -1 else bars[e].low) != p["price"]:
            raise ValueError("Не совпадает цена опоры")
        legs[m["id"]] = leg(bars, e, p, observation)
        if e < WARMUP or e == last:
            anchors[m["id"]] = {"reason":"Недостаточно сохранённых свечей у этой опоры."}
            continue
        note = observation(e+1)
        anchors[m["id"]] = (note if note and note["side"] == side else
                            {"reason":"У этой опоры не выполнено условие нового и удержанного экстремума."})
    return dict(latest=observation(last), forming=edge(bars, last), recent=recent, anchors=anchors, legs=legs,
                marks=titles(patterns(bars, last)), size=len(bars))


@router.get("/waves/{symbol}/{seq}/{tf}")
def wave_overlay(symbol: str, seq: int, tf: str, fingerprint: Annotated[str, Query(pattern="^[a-f0-9]{64}$")]):
    if tf not in FRAMES or not 0 < seq <= 9223372036854775807:
        raise HTTPException(404, "Нет такого интервала или выпуска")
    try:
        with closing(readonly(db())) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM observations WHERE symbol=? AND seq=?", (symbol, seq)).fetchone()
            if not row:
                raise HTTPException(404, "Не найдена карта этого инструмента")
            book = ledger.unpack(row)
        layer = book["layers"][tf]
        if book["fingerprint"] != fingerprint or layer["tf"] != tf or not layer["bars"]:
            raise HTTPException(409, "Выбран другой срез. Откройте карту заново.")
        return JSONResponse(dict(version=VERSION, fingerprint=fingerprint, symbol=symbol, seq=seq,
                                 tf=tf, source=layer["slice"], **inspect(layer)), headers=HEADERS)
    except (*ERRORS, sqlite3.Error, ArithmeticError) as exc:
        raise HTTPException(503, "Проверка свечей карты не пройдена") from exc
