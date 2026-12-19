"""График свечей + свинги (Plotly JSON). Рабочий режим читает реальный OHLCV."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from analysis.count_engine import LAST_BEST_CORRECTION, analyze
from analysis.mtf import weekly_from_daily
from analysis.swing_detector import find_swings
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
    indexed = data.set_index("datetime") if "datetime" in data.columns else data
    weekly = weekly_from_daily(indexed) if isinstance(indexed.index, pd.DatetimeIndex) and demo != 1 else None
    counts = analyze(indexed, symbol=symbol, timeframe="D", htf_df=weekly)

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

    if LAST_BEST_CORRECTION and LAST_BEST_CORRECTION.get("pattern") not in {item.pattern for item in counts}:
        extra = LAST_BEST_CORRECTION
        if len(extra.get("points") or []) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=[data["datetime"].iloc[int(p["idx"])] for p in extra["points"]],
                    y=[float(p["price"]) for p in extra["points"]],
                    mode="lines+markers+text",
                    text=[str(i) for i in range(len(extra["points"]))],
                    textposition="bottom center",
                    line={"width": 2, "dash": "dot", "color": "#0f766e"},
                    name=f"коррекция вне тройки {extra.get('pattern')} {extra.get('status')}",
                )
            )

    primary = counts[0] if counts else None
    for count in counts:
        if count.status == "unlabeled" or len(count.points) < 2:
            continue
        xs = [data["datetime"].iloc[int(p["idx"])] for p in count.points]
        ys = [float(p["price"]) for p in count.points]
        labels = [str(i) for i in range(len(count.points))]
        score_txt = "score нет" if count.score is None else f"score {count.score:.2f}"
        if count.score_coverage is None:
            score_txt += ", покрытие нет"
        else:
            score_txt += f", покрытие {count.score_coverage:.0%}"
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers+text",
                text=labels,
                textposition="top center",
                line={"width": 2, "dash": "solid" if count.role == "primary" else "dot"},
                name=(
                    f"{count.role} {count.pattern} {count.direction} волна {count.current_wave} "
                    f"{count.current_wave_status} {count.status} ({score_txt})"
                ),
            )
        )
        if count.invalidation_price is not None:
            fig.add_hline(
                y=count.invalidation_price,
                line_dash="dash",
                annotation_text=f"отмена {count.invalidation_price:.2f}",
            )
        for target in count.targets:
            if target.get("kind") != "cluster":
                continue
            fig.add_hrect(
                y0=float(target["low"]),
                y1=float(target["high"]),
                fillcolor="rgba(37, 99, 235, 0.12)",
                line_width=0,
            )

    title = f"{symbol} — {source}"
    if primary is not None:
        title += (
            f" · волна {primary.current_wave} {primary.current_wave_status}"
            f" · {primary.status}"
        )
    fig.update_layout(
        title=title,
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
