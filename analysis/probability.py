"""Историческая частота достижения цели. Рабочий ранжир сюда не входит."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from analysis.evidence import MAX_INTERVAL_WIDTH, Episode, Group, frequency_for_screen, historical_counts, interval_width
from analysis.history import HORIZON_BARS
from config import RULES_VERSION

ROOT = Path(__file__).resolve().parents[1]
MARKET_RESEARCH = ROOT / "research" / "stage_e1" / "markets"
POLICY = "stage_e1"
EXPERIMENT = "working_mtf"
DEV_KNOWN_THROUGH = date(2023, 12, 31)
TEST_ISSUED_FROM = date(2024, 1, 1)


def _as_date(value) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return pd.Timestamp(value).date()


def atr_band(distance: float | None, atr: float | None) -> str:
    if distance is None or atr is None or atr <= 0:
        return "unknown"
    ratio = abs(float(distance)) / float(atr)
    if ratio <= 1:
        return "atr_le_1"
    if ratio <= 2:
        return "atr_le_2"
    if ratio <= 4:
        return "atr_le_4"
    return "atr_gt_4"


def boundary_of(pattern: str, wave: str) -> str:
    if str(wave) == "4" and pattern in {"impulse", "leading_diagonal", "ending_diagonal"}:
        return "touch"
    return "strict"


def group_from_episode(episode: dict, *, atr: float | None = None) -> Group | None:
    target = episode.get("primary_target") or {}
    if target.get("price") is None or episode.get("invalidation_price") is None:
        return None
    close = float(episode["close"])
    direction = "up" if str(episode.get("direction")).upper() == "UP" else "down"
    atr_now = atr if atr is not None else episode.get("atr")
    return Group(
        symbol=str(episode.get("symbol") or "").upper(),
        experiment=EXPERIMENT,
        rules=str(episode.get("rules_version") or RULES_VERSION),
        policy=POLICY,
        timeframe="D",
        role=str(episode.get("role") or "primary"),
        pattern=str(episode.get("pattern") or "unknown"),
        wave=str(episode.get("current_wave") or "unknown"),
        direction=direction,
        target_band=atr_band(abs(float(target["price"]) - close), None if atr_now is None else float(atr_now)),
        cancel_band=atr_band(abs(close - float(episode["invalidation_price"])), None if atr_now is None else float(atr_now)),
        boundary=boundary_of(str(episode.get("pattern") or ""), str(episode.get("current_wave") or "")),
        horizon=HORIZON_BARS,
    )


def episode_from_row(row: dict, frame: pd.DataFrame | None = None) -> Episode | None:
    group = group_from_episode(row)
    if group is None:
        return None
    issued = _as_date(row.get("formed_at"))
    if issued is None:
        return None
    formed_idx = int(row["formed_idx"])
    horizon_end = None
    known_at = None
    if frame is not None and formed_idx + HORIZON_BARS < len(frame):
        horizon_end = _as_date(frame.index[formed_idx + HORIZON_BARS])
    event_idx = row.get("event_idx")
    if frame is not None and event_idx is not None:
        known_at = _as_date(frame.index[int(event_idx)])
    elif horizon_end is not None and row.get("outcome") == "expired":
        known_at = horizon_end
    outcome = str(row.get("outcome") or "")
    if outcome not in {"target_first", "invalidated", "ambiguous", "expired", "pending", "no_target"}:
        return None
    return Episode(
        key=str(row.get("episode_id") or ""),
        group=group,
        issued=issued,
        horizon_end=horizon_end,
        known_at=known_at if known_at is not None else horizon_end,
        outcome=outcome,
    )


def load_market_episodes(symbol: str) -> tuple[list[Episode], dict]:
    path = MARKET_RESEARCH / f"{symbol.upper()}_episodes.json"
    meta_path = MARKET_RESEARCH / f"{symbol.upper()}_summary.json"
    if not path.exists() or not meta_path.exists():
        return [], {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = raw.get("E5") or raw.get("episodes") or []
    episodes = []
    calendar = meta.get("calendar") or []
    frame = None
    if calendar:
        frame = pd.DataFrame(index=pd.to_datetime(calendar))
    for row in rows:
        item = episode_from_row(row, frame)
        if item is not None:
            episodes.append(item)
    return episodes, meta


def estimate_for_scenario(symbol: str, panel: dict, scenario: dict, group: Group | None):
    if group is None or scenario.get("status") != "active":
        return None
    episodes, meta = load_market_episodes(symbol)
    if not episodes:
        return None
    recorded = meta.get("daily_data_sha256")
    if not recorded or panel.get("daily_data_sha256") != recorded:
        return None
    return frequency_for_screen(episodes, group, panel, scenario)


def split_validation(episodes: list[Episode]) -> dict:
    development = [
        item
        for item in episodes
        if item.horizon_end is not None
        and item.known_at is not None
        and item.horizon_end <= DEV_KNOWN_THROUGH
        and item.outcome in {"target_first", "invalidated", "ambiguous", "expired"}
    ]
    test = [
        item
        for item in episodes
        if item.issued >= TEST_ISSUED_FROM
        and item.horizon_end is not None
        and item.known_at is not None
        and item.outcome in {"target_first", "invalidated", "ambiguous", "expired"}
    ]
    return {"development": development, "test": test}


def baseline_frequency(episodes: list[Episode]) -> float | None:
    done = [item for item in episodes if item.outcome in {"target_first", "invalidated", "ambiguous", "expired"}]
    if not done:
        return None
    return sum(1 for item in done if item.outcome == "target_first") / len(done)


def frequency_ready(hits: int, n: int) -> bool:
    width = interval_width(hits, n)
    return n > 0 and width is not None and width <= MAX_INTERVAL_WIDTH
