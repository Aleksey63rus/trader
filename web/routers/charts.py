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
from analysis.history import DISPLAY_BARS, display_tail, load_history, snapshot_id, snapshot_path
from analysis.mtf import weekly_from_daily
from analysis.swing_detector import find_swings

log = logging.getLogger("investor.web")

router = APIRouter(prefix="/chart", tags=["chart"])
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_symbol_frame(symbol: str, bars: int) -> tuple[pd.DataFrame, str]:
    """Хвост для совместимости старых вызовов. Расчёт графика этот хвост не использует."""
    frame, name, _source = load_history(symbol)
    return display_tail(frame, bars), name


def analyze_history(symbol: str, history: pd.DataFrame) -> tuple[list, pd.DataFrame | None]:
    weekly = weekly_from_daily(history) if isinstance(history.index, pd.DatetimeIndex) else None
    counts = analyze(history, symbol=symbol, timeframe="D", htf_df=weekly)
    return counts, weekly


def _point_x(point: dict, history: pd.DataFrame):
    stamp = point.get("timestamp")
    if stamp not in (None, ""):
        return pd.Timestamp(stamp)
    return history.index[int(point["idx"])]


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
            history, source, _origin = load_history(symbol)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"нет файла OHLCV для {exc}") from exc
        display = display_tail(history, bars)
        data = display.reset_index(names="datetime")
        indexed = history
    if demo == 1:
        swings = find_swings(data)
        indexed = data.set_index("datetime") if "datetime" in data.columns else data
        counts = analyze(indexed, symbol=symbol, timeframe="D", htf_df=None)
        plot_index = indexed
    else:
        counts, _weekly = analyze_history(symbol, indexed)
        plot_index = indexed
        display_from = data["datetime"].iloc[0]
        swings = [
            point for point in find_swings(indexed.reset_index(names="datetime"))
            if pd.Timestamp(point.timestamp) >= pd.Timestamp(display_from)
        ]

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
        stamp = s.timestamp if demo != 1 else data["datetime"].iloc[s.idx]
        fig.add_trace(
            go.Scatter(
                x=[stamp],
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
                    x=[_point_x(p, plot_index) for p in extra["points"]],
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
        xs = [_point_x(p, plot_index) for p in count.points]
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
        xaxis_range=[data["datetime"].iloc[0], data["datetime"].iloc[-1]],
    )
    # to_json() даёт сериализуемый JSON (в т.ч. numpy → list)
    return JSONResponse(content=json.loads(fig.to_json()))


@router.get("/{symbol}/analysis")
async def chart_analysis(symbol: str, bars: int = DISPLAY_BARS, demo: int = 0) -> JSONResponse:
    """Те же гипотезы, что у графика: полная история, bars только для окна показа."""
    if demo == 1:
        raise HTTPException(status_code=400, detail="демо-ряд не используется в аналитическом срезе")
    try:
        history, source, origin = load_history(symbol)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"нет файла OHLCV для {exc}") from exc
    counts, weekly = analyze_history(symbol, history)
    path, _ = snapshot_path(symbol)
    return JSONResponse(
        content={
            "symbol": symbol.upper(),
            "source": source,
            "origin": origin,
            "data_snapshot_id": snapshot_id(path),
            "analysis_bars": int(len(history)),
            "display_bars": int(len(display_tail(history, bars))),
            "weekly_bars": 0 if weekly is None else int(len(weekly)),
            "analysis_end": str(history.index[-1]),
            "hypotheses": [item.to_dict() for item in counts],
        }
    )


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
