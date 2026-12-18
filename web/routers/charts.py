"""График свечей + свинги (Plotly JSON). Рабочий режим читает реальный OHLCV."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from analysis.swing_detector import find_swings
from analysis.wave_analyzer import find_impulses
from core.data_loader import load_csv

log = logging.getLogger("investor.web")

router = APIRouter(prefix="/chart", tags=["chart"])
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_symbol_frame(symbol: str, bars: int) -> tuple[pd.DataFrame, str]:
    code = symbol.upper()

    def _owned(path: Path) -> bool:
        return path.name.split("_", 1)[0] == code

    daily = sorted(path for path in DATA_DIR.glob(f"{code}_*_D.csv") if _owned(path))
    any_file = daily or sorted(path for path in DATA_DIR.glob(f"{code}_*.csv") if _owned(path))
    if not any_file:
        raise FileNotFoundError(code)
    path = any_file[-1]
    frame = load_csv(path).tail(max(80, min(bars, 2000)))
    return frame, path.name


@router.get("/{symbol}/data")
async def chart_data(symbol: str, bars: int = 220, demo: int = 0) -> JSONResponse:
    """JSON Plotly Figure. demo=1 явно включает синтетический ряд."""
    if demo == 1:
        n = max(80, min(bars, 2000))
        close = pd.Series(range(n), dtype=float) + 100.0
        data = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=n, freq="D"),
                "open": close,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "volume": 1.0,
            }
        )
        source = "демо-свечи, не рыночные данные"
    else:
        try:
            frame, source = load_symbol_frame(symbol, bars)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"нет файла OHLCV для {exc}") from exc
        data = frame.reset_index(names="datetime")
    swings = find_swings(data)
    impulses = find_impulses(swings)

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=data["datetime"],
                open=data["open"],
                high=data["high"],
                low=data["low"],
                close=data["close"],
                name=symbol,
            )
        ]
    )

    for s in swings:
        color = "#2563eb" if s.kind == "HIGH" else "#dc2626"
        fig.add_trace(
            go.Scatter(
                x=[data["datetime"].iloc[s.idx]],
                y=[s.price],
                mode="markers",
                marker={"size": 9, "color": color, "symbol": "circle"},
                name=f"swing {s.kind}",
                showlegend=False,
            )
        )

    for imp in impulses[-3:]:
        xs = [data["datetime"].iloc[p.idx] for p in imp.points]
        ys = [p.price for p in imp.points]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line={"width": 2, "dash": "solid"},
                name=f"impulse {imp.direction} ({imp.confidence_score:.0%})",
            )
        )

    fig.update_layout(
        title=f"{symbol} — {source}",
        xaxis_title="Время",
        yaxis_title="Цена",
        template="plotly_white",
        height=640,
        xaxis_rangeslider_visible=False,
    )
    # to_json() даёт сериализуемый JSON (в т.ч. numpy → list)
    return JSONResponse(content=json.loads(fig.to_json()))


@router.get("/{symbol}/view", response_class=HTMLResponse)
async def chart_view(symbol: str, demo: int = 0) -> str:
    """Страница с Plotly.js (CDN). demo=1 явно помечает синтетический ряд."""
    banner = ""
    if demo == 1:
        banner = (
            '<p id="demo-banner" style="background:#fde68a;color:#111;padding:.6rem 1rem">'
            "Демонстрационный режим demo=1: свечи синтетические, это не рыночные данные."
            "</p>"
        )
    return f"""<!DOCTYPE html>
<html lang="ru"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>График {symbol}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
</head><body style="font-family:system-ui;margin:1rem">
<p><a href="/">← Главная</a> · <a href="/trades">Сделки</a></p>
{banner}
<div id="g" style="width:100%;height:680px"></div>
<script>
fetch('/chart/{symbol}/data?demo={demo}').then(r=>r.json()).then(fig => {{
  Plotly.newPlot('g', fig.data, fig.layout, {{responsive:true}});
}});
</script>
</body></html>"""
