"""График и сценарии ровно на выбранное закрытие снимка этапа E."""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from analysis.chart_history import load_chart_frame
from analysis.data_fingerprint import data_slice_id
from analysis.history import DISPLAY_BARS, market_db_path
from analysis.scenario_panel import build_scenario_panel
from analysis.scenario_timeline import SYMBOLS, archive, day_panel
from analysis.contour import ACTIVE_SYMBOLS, FROZEN_DETAIL, is_frozen
from analysis.versions import archive_versions
from config import RULES_VERSION
from market_sessions.known_gaps import known_gap_notes
from scenario_journal.fingerprint import STARTUP_FINGERPRINT, panel_fingerprint
from scenario_journal.reconstruction import get_reconstruction
from web.routers.charts import analyze_history

router = APIRouter()
WEB = Path(__file__).resolve().parents[1]


@router.get("/scenarios", include_in_schema=False)
def scenarios():
    return FileResponse(WEB/"templates"/"scenarios.html")


@router.get("/assets/plotly.min.js", include_in_schema=False)
def plotly_bundle():
    return FileResponse(Path(plotly.__file__).parent/"package_data"/"plotly.min.js",
                        media_type="text/javascript", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/api/scenarios/{symbol}")
def scenario_history(symbol: str, as_of: str | None = None, bars: int = DISPLAY_BARS):
    code = symbol.upper()
    if code not in SYMBOLS:
        raise HTTPException(404, "Этот архив доступен только для Сбербанка и индекса Мосбиржи.")
    try:
        frame, rows, days, snapshot = archive(code)
        if not days:
            raise ValueError
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(503, "Не удалось сверить архив с исходными данными. Оценки скрыты.") from exc
    if as_of is not None:
        try:
            if date.fromisoformat(as_of).isoformat() != as_of:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(400, "Выберите дату на календаре.") from exc
    pos = len(days)-1 if as_of is None else next((i for i,d in enumerate(days) if d["date"] == as_of), None)
    if pos is None:
        raise HTTPException(404, "За этот день нет расчёта. Выберите другую дату в пределах архива.")
    day = days[pos]
    try:
        panel = day_panel(frame, rows, day, snapshot)
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise HTTPException(503, "Не удалось сопоставить сценарии и свечи за этот день.") from exc
    end = int(day["idx"])+1
    display = frame.iloc[:end].tail(max(20, min(2000, bars)))
    candles = [[str(t.date()), o, h, l, c] for t, o, h, l, c in
               display[["open","high","low","close"]].itertuples(name=None)]
    return {
        "scenario_panel": panel, "candles": candles, "analysis_bars": end,
        "display_bars": len(candles), "previous": days[pos-1]["date"] if pos else None,
        "next": days[pos+1]["date"] if pos+1 < len(days) else None,
        "first": days[0]["date"], "last": days[-1]["date"],
        "versions": archive_versions(stored_rules=rows[0]["rules_version"]),
        "scenario_view_policy": panel["policy"],
    }


LIVE_SYMBOLS = ACTIVE_SYMBOLS


@router.get("/history", include_in_schema=False)
def history_page():
    page = (WEB / "templates" / "history.html").read_text(encoding="utf-8")
    link = '<a id="wave-book" href="/waves/SBER" hidden>Семь интервалов на дату</a>'
    return HTMLResponse(page.replace("<!--wave-book-->", link))


@router.get("/api/live-scenarios/{symbol}")
async def live_scenario_history(symbol: str, as_of: str | None = None, bars: int = DISPLAY_BARS):
    code = symbol.upper()
    if code not in LIVE_SYMBOLS:
        raise HTTPException(404, FROZEN_DETAIL if is_frozen(code) else "Полная история сценариев доступна для рабочего списка SBER, GAZP и IMOEX2.")
    try:
        frame = load_chart_frame(code, "D")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Для этого инструмента нет сохранённой истории.") from exc
    days = [str(pd.Timestamp(stamp).date()) for stamp in frame.index]
    if as_of is not None:
        try:
            if date.fromisoformat(as_of).isoformat() != as_of:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(400, "Выберите дату на календаре.") from exc
        if as_of not in days:
            raise HTTPException(404, "За этот день нет расчёта. Выберите другую дату в пределах архива.")
        end = days.index(as_of) + 1
    else:
        end = len(days)
    prefix = frame.iloc[:end]
    import asyncio

    quality_notes = known_gap_notes(code, prefix, market_db_path(code))
    snapshot = f"{code}:D:{data_slice_id(prefix)[:16]}:{RULES_VERSION}"

    def build_panel():
        counts, higher = analyze_history(code, prefix, "D")
        return build_scenario_panel(symbol=code, frame=prefix, counts=counts, snapshot=snapshot,
                                    weekly_bars=0 if higher is None else int(len(higher)))

    panel, reconstruction = await asyncio.to_thread(get_reconstruction, code, prefix, quality_notes, build_panel)
    display = prefix.tail(max(20, min(2000, bars)))
    candles = [
        [str(pd.Timestamp(stamp).date()), o, h, l, c, v]
        for stamp, o, h, l, c, v in display[["open", "high", "low", "close", "volume"]].itertuples(name=None)
    ]
    pos = end - 1
    return {
        "scenario_panel": panel, "candles": candles, "analysis_bars": end,
        "display_bars": len(candles), "previous": days[pos - 1] if pos else None,
        "next": days[pos + 1] if pos + 1 < len(days) else None,
        "first": days[0], "last": days[-1],
        "quality_notes": quality_notes,
        "code_sha256": STARTUP_FINGERPRINT,
        "panel_sha256": panel_fingerprint(panel, quality_notes),
        "reconstruction": reconstruction,
        "source": "full_history",
    }
