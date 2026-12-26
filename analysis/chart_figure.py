"""Тёмный график: свечи, объём, зигзаг, Фибоначчи и примерное продолжение волны."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis.chart_overlay import (
    degree_label,
    degree_text_color,
    fibonacci_levels,
    fibonacci_measurement,
    point_labels,
    projected_leg,
    wave_marker_symbol,
)
from analysis.chart_review import channel_lines, degree_ru
from analysis.history import POINT_SYMBOLS
from analysis.labels_ru import direction_ru, pattern_ru, role_ru, status_ru
from analysis.models import WaveCount
from analysis.te_checklist import wave_line_color

BG = "#0b1220"
GRID = "#243044"
TEXT = "#e8edf5"
UP = "#26a69a"
DOWN = "#ef5350"
FIB = "#f5c451"
ZIGZAG = "#f0b429"
PROJECTED = "#7dd3fc"


def price_unit(symbol: str, *, inflected: bool = False) -> str:
    point = symbol.upper() in POINT_SYMBOLS
    if inflected:
        return "пунктах" if point else "рублях"
    return "пункты" if point else "₽"


def swing_label_positions(prices: list[float]) -> list[str]:
    positions = []
    for index, price in enumerate(prices):
        previous = prices[index - 1] if index else price
        following = prices[index + 1] if index + 1 < len(prices) else price
        low = price <= previous and price <= following
        positions.append("bottom center" if low else "top center")
    return positions


def _stamp(point: dict, frame: pd.DataFrame):
    raw = point.get("timestamp")
    if raw not in (None, ""):
        return pd.Timestamp(raw)
    return frame.index[int(point["idx"])]


def _future(frame: pd.DataFrame, after_idx: int, bars_ahead: int):
    base = frame.index[min(max(int(after_idx), 0), len(frame) - 1)]
    if not isinstance(frame.index, pd.DatetimeIndex) or len(frame) < 2:
        return base
    step = frame.index.to_series().diff().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        step = pd.Timedelta(days=1)
    return base + step * int(bars_ahead)


def _combination_labels(combination: dict) -> list[str]:
    points = combination.get("points") or []
    name = str(combination.get("label") or "W-X-Y")
    letters = [part for part in name.split("-") if part]
    if not points:
        return []
    labels = [""] * len(points)
    labels[0] = letters[0] if letters else name
    index = 0
    for leg_no, leg in enumerate(combination.get("legs") or []):
        index += 5 if leg == "triangle" else 3
        if index < len(labels) and leg_no + 1 < len(letters):
            labels[index] = letters[leg_no + 1]
    if letters and labels[-1] == "":
        labels[-1] = letters[-1]
    return labels


def clip_to_window(xs, ys, labels, left, right, *, keep_neighbors: bool = True):
    if not xs:
        return list(xs), list(ys), list(labels or []), True
    stamps = [pd.Timestamp(value) for value in xs]
    inside = [index for index, stamp in enumerate(stamps) if left <= stamp <= right]
    if not inside:
        return [], [], [], True
    labels = list(labels or [""] * len(xs))
    if keep_neighbors:
        start = inside[0] - 1 if inside[0] else inside[0]
        end = inside[-1] + 1 if inside[-1] + 1 < len(xs) else inside[-1]
        chosen = list(range(start, end + 1))
    else:
        chosen = inside
    outside = any(stamp < left or stamp > right for stamp in stamps)
    return [xs[i] for i in chosen], [ys[i] for i in chosen], [labels[i] for i in chosen], outside


def add_recent_count(figure, count: WaveCount | None, analysis: pd.DataFrame) -> bool:
    """Отдельная выключенная разметка; не добавляет целей, канала или вероятностей."""
    if count is None or count.role != "recent" or count.status != "developing" or len(count.points) < 3:
        return False
    candles = next((trace for trace in figure.data if trace.name == "Свечи"), None)
    if candles is None or candles.x is None or len(candles.x) == 0:
        return False
    left, right = pd.Timestamp(candles.x[0]), pd.Timestamp(candles.x[-1])
    xs = [_stamp(point, analysis) for point in count.points]
    ys = [float(point["price"]) for point in count.points]
    xs, ys, labels, _ = clip_to_window(xs, ys, point_labels(count), left, right)
    if not xs:
        return False
    figure.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="lines+markers+text", text=labels, textposition=swing_label_positions(ys),
            textfont={"color": "#c4b5fd", "size": 14}, name="Предварительная разметка",
            visible=False, showlegend=False, cliponaxis=True,
            line={"width": 2, "dash": "dot", "color": "#c4b5fd"},
            marker={"size": 8, "color": "#c4b5fd"},
            hovertemplate="Предварительная гипотеза; структура не подтверждена<extra></extra>",
        ),
        row=1, col=1,
    )
    return True


def _ru_price(value: float) -> str:
    return f"{float(value):.2f}".replace(".", ",")


def _labels_are_dense(xs, left, right) -> bool:
    stamps = [pd.Timestamp(value) for value in xs if value not in (None, "")]
    if len(stamps) < 2:
        return False
    span = pd.Timestamp(right) - pd.Timestamp(left)
    if span <= pd.Timedelta(0):
        return False
    gaps = [stamps[index] - stamps[index - 1] for index in range(1, len(stamps))]
    return min(gaps) < span * 0.02


def _add_label_annotations(
    figure,
    xs,
    ys,
    labels,
    positions,
    color: str,
    size: int,
    dense: bool,
    name: str,
    start_index: int = 0,
) -> int:
    labeled = [(stamp, price, label, position) for stamp, price, label, position in zip(xs, ys, labels, positions) if label]
    for offset, (stamp, price, label, position) in enumerate(labeled):
        index = start_index + offset
        above = str(position).startswith("top")
        figure.add_annotation(
            x=stamp,
            y=price,
            text=str(label),
            name=name,
            showarrow=False,
            xref="x",
            yref="y",
            xanchor="left" if dense else "center",
            yanchor="bottom" if above else "top",
            yshift=(20 if above else -20) + ((index % 2) * 10 if dense and above else (-(index % 2) * 10 if dense else 0)),
            xshift=(14 + index * 18) if dense else 0,
            font={"color": color, "size": size},
        )
    return start_index + len(labeled)


def _point_stamp(point: dict, frame: pd.DataFrame):
    return pd.Timestamp(_stamp(point, frame))


def with_prior_context(
    display: pd.DataFrame,
    analysis: pd.DataFrame,
    counts: list[WaveCount],
    prior: list[list[WaveCount]] | None,
) -> pd.DataFrame:
    """Показывает завершённую волну перед текущим счётом, даже если она началась чуть левее окна."""
    if display.empty or analysis is None or analysis.empty or not prior:
        return display
    left = pd.Timestamp(display.index[0])
    right = pd.Timestamp(display.index[-1])
    anchors = [left]
    for count in counts or []:
        if count.status == "unlabeled" or not count.points:
            continue
        start = _point_stamp(count.points[0], analysis)
        if start <= right:
            anchors.append(start)
    horizon = min(anchors)
    needed = left
    for chain in prior:
        for item in chain:
            if not item.points:
                continue
            start = _point_stamp(item.points[0], analysis)
            end = _point_stamp(item.points[-1], analysis)
            if end >= horizon and start < needed and end <= right:
                needed = start
    if needed >= left:
        return display
    extended = analysis.loc[(analysis.index >= needed) & (analysis.index <= right)]
    return extended if len(extended) else display


def visible_price_range(display: pd.DataFrame, extra: list[float]) -> list[float]:
    low = float(pd.to_numeric(display["low"], errors="coerce").min())
    high = float(pd.to_numeric(display["high"], errors="coerce").max())
    span = max(high - low, abs(high) * 0.02, 1e-6)
    for price in extra:
        if low - span * 0.35 <= float(price) <= high + span * 0.35:
            low = min(low, float(price))
            high = max(high, float(price))
    pad = span * 0.12
    return [low - pad, high + pad]


def build_figure(
    symbol: str,
    display: pd.DataFrame,
    analysis: pd.DataFrame,
    counts: list[WaveCount],
    swings: list,
    *,
    source: str,
    open_bar: bool = False,
    combination: dict | None = None,
    prior: list[list[WaveCount]] | None = None,
    higher_count: WaveCount | None = None,
    higher_prior: list[WaveCount] | None = None,
    extend_prior: bool = True,
    max_display_bars: int | None = None,
    partial_month: dict | None = None,
    turnover: pd.Series | None = None,
) -> go.Figure:
    if extend_prior:
        display = with_prior_context(display, analysis, counts, prior)
    if max_display_bars is not None and len(display) > max_display_bars:
        display = display.tail(max_display_bars)
    if partial_month is not None:
        partial_index = pd.DatetimeIndex([partial_month["timestamp"]], name=display.index.name)
        partial_frame = pd.DataFrame([{key: partial_month[key] for key in ("open", "high", "low", "close", "volume")}], index=partial_index)
        display = pd.concat([display, partial_frame])
    data = display.reset_index(names="datetime")
    colors = [UP if float(row.close) >= float(row.open) else DOWN for row in data.itertuples()]
    axis_left = pd.Timestamp(display.index[0])
    axis_right = pd.Timestamp(display.index[-1])
    swings = [
        point for point in swings
        if axis_left <= pd.Timestamp(point.timestamp) <= axis_right
    ]
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.78, 0.22],
    )
    details = []
    for row in data.itertuples():
        parts = []
        if partial_month is not None and pd.Timestamp(row.datetime) == pd.Timestamp(partial_month["timestamp"]):
            parts.append(f"Незавершённый месяц; сохранённые данные по {partial_month['last_day']}. Не участвует в расчёте волн.")
        if getattr(row, "shortened", False):
            parts.append(f"Короткая часть сессии: {int(row.source_hours)} ч., до {pd.Timestamp(row.period_end):%d.%m.%Y %H:%M}")
        source_text = getattr(row, "source", None)
        if isinstance(source_text, str) and source_text:
            parts.append(f"Источник: {source_text}")
        details.append("<br>".join(parts))
    figure.add_trace(
        go.Candlestick(
            x=data["datetime"],
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            text=details,
            hovertemplate="%{x}<br>Открытие %{open:,.2f}<br>Максимум %{high:,.2f}<br>Минимум %{low:,.2f}<br>Закрытие %{close:,.2f}<br>%{text}<extra></extra>",
            name="Свечи",
            increasing={"line": {"color": UP}, "fillcolor": UP},
            decreasing={"line": {"color": DOWN}, "fillcolor": DOWN},
        ),
        row=1,
        col=1,
    )
    volume = pd.to_numeric(data["volume"], errors="coerce").fillna(0.0)
    zero_volume = float(volume.abs().sum()) == 0.0
    if zero_volume:
        figure.add_trace(
            go.Scatter(
                x=data["datetime"],
                y=[0.0] * len(data),
                mode="lines",
                name="Объём",
                line={"color": GRID, "width": 1},
                hovertemplate="Объём нулевой<extra></extra>",
            ),
            row=2,
            col=1,
        )
        figure.add_annotation(
            text="Объём в этом ряду нулевой",
            name="Объём нулевой",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.55,
            showarrow=False,
            font={"color": "#f5d38a", "size": 13},
        )
    else:
        figure.add_trace(
            go.Bar(
                x=data["datetime"],
                y=volume,
                name="Объём",
                marker={"color": colors},
                hovertemplate="Объём %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
    amount = turnover.reindex(display.index) if turnover is not None else pd.Series(index=display.index, dtype=float)
    if partial_month is not None:
        amount.loc[pd.Timestamp(partial_month["timestamp"])] = partial_month.get("value")
    amount = pd.to_numeric(amount, errors="coerce")
    figure.add_trace(
        go.Bar(x=data["datetime"], y=[None if pd.isna(value) else float(value) for value in amount],
               name="Оборот", visible=False, marker={"color": colors},
               hovertemplate="Оборот %{y:,.0f} ₽<extra></extra>"),
        row=2, col=1,
    )
    if open_bar and len(data):
        last = data.iloc[-1]
        figure.add_trace(
            go.Scatter(
                x=[last["datetime"]],
                y=[float(last["high"])],
                mode="markers+text",
                name="Незакрытая свеча",
                text=["незакрытая"],
                textposition="top center",
                textfont={"color": "#f5d38a", "size": 11},
                marker={"size": 9, "color": "#f5d38a", "symbol": "diamond"},
                hovertemplate="Последняя свеча ещё не закрыта<extra></extra>",
                cliponaxis=False,
            ),
            row=1,
            col=1,
        )
    if swings:
        figure.add_trace(
            go.Scatter(
                x=[point.timestamp for point in swings],
                y=[point.price for point in swings],
                mode="lines+markers",
                name="Зигзаг",
                line={"color": ZIGZAG, "width": 1.4},
                marker={"size": 5, "color": ZIGZAG},
            ),
            row=1,
            col=1,
        )

    overlay_prices: list[float] = []
    fib_labels: list[tuple[float, str]] = []
    fib_last_x = None
    offscale_projection: list[tuple[object, float, str]] = []
    primary = next((item for item in counts if item.role == "primary"), None)
    candle_low = float(pd.to_numeric(display["low"], errors="coerce").min())
    candle_high = float(pd.to_numeric(display["high"], errors="coerce").max())
    candle_span = max(candle_high - candle_low, abs(candle_high) * 0.02, 1e-6)
    primary_in_window = False
    if primary is not None:
        primary_in_window = any(
            axis_left <= pd.Timestamp(_stamp(point, analysis)) <= pd.Timestamp(display.index[-1])
            for point in primary.points
        )
    if primary is not None and primary_in_window:
        last_x = data["datetime"].iloc[-1]
        for level in fibonacci_levels(primary):
            price = float(level["price"])
            if price < candle_low - candle_span * 0.2 or price > candle_high + candle_span * 0.2:
                continue
            figure.add_trace(
                go.Scatter(
                    x=[data["datetime"].iloc[0], last_x],
                    y=[level["price"], level["price"]],
                    mode="lines",
                    name="Фибоначчи",
                    legendgroup="fib",
                    showlegend=level["ratio"] == 0.0,
                    opacity=0.42,
                    line={"color": FIB, "width": 1, "dash": "dot"},
                    hovertemplate=f"{level['ratio']:.3f} · %{{y:.2f}}<extra>Фибоначчи</extra>",
                ),
                row=1,
                col=1,
            )
            overlay_prices.append(float(level["price"]))
            ratio = f"{100 * float(level['ratio']):g}".replace(".", ",")
            fib_labels.append((price, f"{ratio}% · {_ru_price(price)}"))
        fib_last_x = last_x

    projected = False
    count_outside = False
    dense_labels: list[tuple] = []
    edge_wave_labels: list[tuple] = []
    cancel_price = None
    display_right = pd.Timestamp(display.index[-1])
    for count in counts:
        if count.status == "unlabeled" or len(count.points) < 2:
            continue
        labels = point_labels(count)
        if count.truncated and labels:
            labels = list(labels)
            labels[-1] = (labels[-1] + " усечение").strip()
        xs = [_stamp(point, analysis) for point in count.points]
        ys = [float(point["price"]) for point in count.points]
        xs, ys, labels, outside = clip_to_window(xs, ys, labels, axis_left, pd.Timestamp(display.index[-1]))
        if count.role == "primary" and outside:
            count_outside = True
        if not xs:
            continue
        overlay_prices.extend(
            price for stamp, price in zip(xs, ys)
            if axis_left <= pd.Timestamp(stamp) <= pd.Timestamp(display.index[-1])
        )
        primary_line = count.role == "primary"
        line_color = wave_line_color(count, primary=primary_line or count.role == "rejected")
        positions = swing_label_positions(ys)
        if primary_line:
            visible_labels = []
            for stamp, price, label in zip(xs, ys, labels):
                if label and not (axis_left <= pd.Timestamp(stamp) <= display_right):
                    edge_wave_labels.append((pd.Timestamp(stamp), float(price), str(label)))
                    visible_labels.append("")
                else:
                    visible_labels.append(label)
            labels = visible_labels
        dense = _labels_are_dense(xs, axis_left, display.index[-1])
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers" if dense and primary_line else "lines+markers+text",
                text=None if dense and primary_line else labels,
                textposition=None if dense and primary_line else positions,
                textfont={"color": degree_text_color(count.degree), "size": 14},
                name=f"{role_ru(count.role)} · {pattern_ru(count.pattern)} · {degree_ru(count.degree)}",
                visible=True if primary_line or count.role == "rejected" else False,
                cliponaxis=False,
                line={"width": 2.2 if primary_line or count.role == "rejected" else 1.4, "dash": "solid" if primary_line or count.role == "rejected" else "dot", "color": line_color},
                marker={"size": 8, "color": line_color, "symbol": wave_marker_symbol(count.pattern)},
                hovertemplate=(
                    f"{role_ru(count.role)}<br>{pattern_ru(count.pattern)}, {direction_ru(count.direction)}<br>"
                    f"волна {count.current_wave}: {status_ru(count.current_wave_status)}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        if dense and primary_line:
            dense_labels.append((xs, ys, labels, positions, TEXT, "Основной сценарий"))
        projection = projected_leg(count) if primary_line else []
        if projection:
            future_x = [_future(analysis, item["after_idx"], item["bars_ahead"]) for item in projection]
            projected = True
            proj_x = [xs[-1]] + future_x
            proj_y = [ys[-1]] + [item["price"] for item in projection]
            proj_text = [""] + [degree_label(item["label"], count.degree) for item in projection]
            span = display_right - axis_left
            pad = span * 0.12 if span > pd.Timedelta(0) else pd.Timedelta(days=5)
            kept_x, kept_y, kept_text = [], [], []
            for stamp, price, label in zip(proj_x, proj_y, proj_text):
                if axis_left <= pd.Timestamp(stamp) <= display_right + pad:
                    kept_x.append(stamp)
                    kept_y.append(price)
                    kept_text.append(label)
                elif label:
                    offscale_projection.append((stamp, float(price), str(label)))
            proj_x, proj_y, proj_text = kept_x, kept_y, kept_text
            if not proj_x:
                continue
            overlay_prices.extend(float(price) for price in proj_y)
            near = candle_span * 0.35
            visible_text = []
            for stamp, price, label in zip(proj_x, proj_y, proj_text):
                if label and not (candle_low - near <= float(price) <= candle_high + near):
                    offscale_projection.append((stamp, float(price), str(label)))
                    visible_text.append("")
                else:
                    visible_text.append(label)
            proj_text = visible_text
            proj_positions = swing_label_positions(proj_y)
            proj_dense = _labels_are_dense(proj_x, axis_left, display_right + pad) or (dense and primary_line)
            figure.add_trace(
                go.Scatter(
                    x=proj_x,
                    y=proj_y,
                    mode="lines+markers" if proj_dense else "lines+markers+text",
                    text=None if proj_dense else proj_text,
                    textposition=None if proj_dense else proj_positions,
                    textfont={"color": PROJECTED, "size": 14},
                    name="Проекция",
                    cliponaxis=True,
                    line={"color": PROJECTED, "width": 1.6, "dash": "dash"},
                    marker={"size": 7, "symbol": "diamond", "color": PROJECTED},
                    hovertemplate="%{y:.2f}<extra>Ориентир, не обязательная цель</extra>",
                ),
                row=1,
                col=1,
            )
            if proj_dense:
                dense_labels.append((proj_x, proj_y, proj_text, proj_positions, PROJECTED, "Проекция"))
        count_in_window = any(
            axis_left <= pd.Timestamp(stamp) <= pd.Timestamp(display.index[-1])
            for stamp in [_stamp(point, analysis) for point in count.points]
        )
        channel = channel_lines(count, analysis) if count_in_window else None
        if channel is not None:
            figure.add_trace(
                go.Scatter(
                    x=channel["x"],
                    y=channel["base"],
                    mode="lines",
                    name="Канал",
                    legendgroup="primary" if primary_line else "alternate",
                    visible=True if primary_line else False,
                    line={"color": "#94a3b8", "width": 1, "dash": "dot"},
                    hovertemplate="канал 2–4<br>%{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
            figure.add_trace(
                go.Scatter(
                    x=channel["x"],
                    y=channel["upper"],
                    mode="lines",
                    name="Канал",
                    legendgroup="primary" if primary_line else "alternate",
                    visible=True if primary_line else False,
                    line={"color": "#94a3b8", "width": 1, "dash": "dot"},
                    hovertemplate="канал 2–4<br>%{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
        if count.invalidation_price is not None and primary_line and count.status == "developing":
            invalidation = float(count.invalidation_price)
            cancel_price = invalidation
            if candle_low - candle_span * 0.2 <= invalidation <= candle_high + candle_span * 0.2:
                overlay_prices.append(invalidation)
            figure.add_hline(
                y=float(count.invalidation_price),
                line_dash="dash",
                line_color=DOWN,
                annotation_text="отмена",
                annotation_font_color=DOWN,
                annotation_position="top left",
                row=1,
                col=1,
            )

    def _add_history_trace(count: WaveCount, *, name: str, group: str, color: str, visible: bool, dash: str) -> None:
        if count.status == "unlabeled" or len(count.points) < 2:
            return
        labels = point_labels(count)
        xs = [_stamp(point, analysis) for point in count.points]
        ys = [float(point["price"]) for point in count.points]
        xs, ys, labels, _outside = clip_to_window(xs, ys, labels, axis_left, pd.Timestamp(display.index[-1]))
        if not xs:
            return
        overlay_prices.extend(
            price for stamp, price in zip(xs, ys)
            if axis_left <= pd.Timestamp(stamp) <= pd.Timestamp(display.index[-1])
        )
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers+text",
                text=labels,
                textposition=swing_label_positions(ys),
                textfont={"color": degree_text_color(count.degree), "size": 12},
                name=name,
                legendgroup=group,
                visible=visible,
                cliponaxis=False,
                line={"width": 1.6, "dash": dash, "color": color},
                marker={"size": 7, "color": color, "symbol": wave_marker_symbol(count.pattern)},
                hovertemplate=(
                    f"{name}<br>{pattern_ru(count.pattern)}, {direction_ru(count.direction)}<br>"
                    f"волна {count.current_wave}: {status_ru(count.current_wave_status)}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    for index, chain in enumerate(prior or []):
        for item in chain:
            _add_history_trace(
                item,
                name="Предыдущие волны",
                group=f"prior-{index}",
                color=wave_line_color(item, primary=False),
                visible=index == 0,
                dash="dot",
            )
    for item in higher_prior or []:
        _add_history_trace(
            item,
            name="Старший таймфрейм",
            group="higher",
            color=wave_line_color(item, primary=False),
            visible=True,
            dash="dash",
        )
    if higher_count is not None:
        _add_history_trace(
            higher_count,
            name="Старший таймфрейм",
            group="higher",
            color=wave_line_color(higher_count, primary=True),
            visible=True,
            dash="dash",
        )
    higher_drawn = any(getattr(trace, "name", "") == "Старший таймфрейм" for trace in figure.data)
    if not higher_drawn and higher_count is not None and higher_count.status != "unlabeled" and higher_count.points:
        from analysis.wave_chain import higher_note

        chart_tf = next((item.timeframe for item in counts if item.timeframe), "")
        note = higher_note(higher_count, chart_tf)
        if note:
            figure.add_annotation(
                x=0,
                y=1.02,
                xref="paper",
                yref="paper",
                text=note,
                name="Старший таймфрейм",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font={"color": "#f0b429", "size": 12},
            )

    if combination and combination.get("points"):
        points = combination["points"]
        combo_x = [pd.Timestamp(point["timestamp"]) for point in points]
        combo_y = [float(point["price"]) for point in points]
        combo_x, combo_y, combo_text, _outside = clip_to_window(
            combo_x, combo_y, _combination_labels(combination), axis_left, pd.Timestamp(display.index[-1])
        )
        overlay_prices.extend(
            price for stamp, price in zip(combo_x, combo_y)
            if axis_left <= pd.Timestamp(stamp) <= pd.Timestamp(display.index[-1])
        )
        if combo_x:
            figure.add_trace(
                go.Scatter(
                    x=combo_x,
                    y=combo_y,
                    mode="lines+markers+text",
                    name="Комбинация",
                    visible=False,
                    text=combo_text,
                    textposition=swing_label_positions(combo_y),
                    textfont={"color": "#c4b5fd", "size": 13},
                    cliponaxis=False,
                    line={"color": "#c4b5fd", "width": 2.2, "dash": "dash"},
                    marker={"size": 8, "color": "#c4b5fd"},
                    hovertemplate="Комбинация, не основной счёт и без сценария<extra></extra>",
                ),
                row=1,
                col=1,
            )

    unit = price_unit(symbol)
    unit_in = price_unit(symbol, inflected=True)
    source_label = {"MOEX ISS sqlite": "история Мосбиржи"}.get(source, source)
    primary = next((item for item in counts if item.role == "primary"), None)
    degree = f"{degree_ru(primary.degree)} степень" if primary is not None else "степень не указана"
    span = axis_right - axis_left
    pad = span * (0.12 if projected else 0.08) if span > pd.Timedelta(0) else pd.Timedelta(days=5)
    axis_right = axis_right + pad
    price_range = visible_price_range(display, overlay_prices)
    low, high = price_range
    inset = max(high - low, 1e-6) * 0.03
    for trace in figure.data:
        if getattr(trace, "name", "") == "Проекция" and getattr(trace, "y", None) is not None:
            trace.y = [min(max(float(value), low), high) for value in trace.y]
    last_x = fib_last_x if fib_last_x is not None else (data["datetime"].iloc[-1] if len(data) else axis_right)
    label_x = pd.Timestamp(last_x) + (axis_right - pd.Timestamp(last_x)) * 0.35
    slot = 0
    for xs, ys, labels, positions, color, name in dense_labels:
        slot = _add_label_annotations(figure, xs, ys, labels, positions, color, 14, True, name, slot)
    for stamp, price, label in edge_wave_labels:
        edge_x = axis_left if stamp < axis_left else axis_right
        edge_y = min(max(float(price), low + inset), high - inset)
        figure.add_annotation(
            x=edge_x,
            y=edge_y,
            text=label if low <= float(price) <= high else f"{label} · {_ru_price(price)}",
            name="Основной сценарий",
            showarrow=False,
            xref="x",
            yref="y",
            xanchor="left" if stamp < axis_left else "right",
            yanchor="middle",
            font={"color": TEXT, "size": 14},
        )
    ordered_fib = sorted(fib_labels, key=lambda item: item[0])
    min_gap = max(high - low, 1e-6) * 0.028
    placed_y: list[float] = []
    for price, text in ordered_fib:
        y = float(price)
        if cancel_price is not None and abs(y - float(cancel_price)) < min_gap:
            y = float(cancel_price) + min_gap if y >= float(cancel_price) else float(cancel_price) - min_gap
        if placed_y and y - placed_y[-1] < min_gap:
            y = placed_y[-1] + min_gap
        placed_y.append(y)
        figure.add_annotation(
            x=label_x,
            y=y,
            text=text,
            name="Фибоначчи",
            showarrow=False,
            xref="x",
            yref="y",
            xanchor="left",
            yanchor="middle",
            font={"color": FIB, "size": 11},
        )
    seen_projection = set()
    for stamp, price, label in offscale_projection:
        stamp = pd.Timestamp(stamp)
        price = float(price)
        key = (str(label), round(price, 4), str(stamp))
        if key in seen_projection:
            continue
        seen_projection.add(key)
        if stamp < axis_left:
            edge_x = axis_left
        elif stamp > axis_right:
            edge_x = axis_right
        else:
            edge_x = stamp
        if low <= price <= high:
            edge_y = price
            yanchor = "middle"
        elif price > high:
            edge_y = high - inset
            yanchor = "top"
        else:
            edge_y = low + inset
            yanchor = "bottom"
        figure.add_annotation(
            x=edge_x,
            y=edge_y,
            text=f"{label} · {_ru_price(price)}",
            name="Проекция",
            showarrow=False,
            xref="x",
            yref="y",
            xanchor="right" if edge_x >= axis_right else ("left" if edge_x <= axis_left else "center"),
            yanchor=yanchor,
            font={"color": PROJECTED, "size": 12},
        )
    figure.update_layout(
        title=f"{symbol.upper()} · {source_label} · цена в {unit_in} · без поправок на выплаты · {degree}",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font={"color": TEXT, "family": "Segoe UI, sans-serif"},
        height=640,
        autosize=True,
        margin={"t": 48, "b": 24, "l": 56, "r": 72},
        showlegend=False,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, range=[axis_left, axis_right], row=1, col=1)
    figure.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, title_text="Время", range=[axis_left, axis_right], row=2, col=1)
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, title_text=f"Цена, {unit}", range=price_range, row=1, col=1)
    if zero_volume:
        figure.update_yaxes(showgrid=False, title_text="Объём", range=[-0.2, 1.2], showticklabels=False, row=2, col=1)
    else:
        figure.update_yaxes(showgrid=False, title_text="Объём", row=2, col=1)
    figure.update_layout(meta={
        "symbol": symbol.upper(),
        "zero_volume": zero_volume,
        "count_outside_window": count_outside,
        "fib_measurement": fibonacci_measurement(primary) if primary is not None and primary_in_window else None,
        "display_bars": len(display),
        "partial_month": None if partial_month is None else {"last_day": partial_month["last_day"], "timestamp": str(partial_month["timestamp"])},
        "turnover_available": int(amount.notna().sum()),
        "turnover_missing": int(amount.isna().sum()),
    })
    return figure
