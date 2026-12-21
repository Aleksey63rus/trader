"""Контракт счёта. Один объект на гипотезу, снимок данных — на прогон."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from config import RULES_VERSION


@dataclass
class WaveCount:
    symbol: str
    timeframe: str
    degree: str
    pattern: str
    status: str
    direction: str
    role: str = "primary"
    structure_confirmed: bool = False
    truncated: bool = False
    truncation_confirmed: bool = False
    overlap_exception: bool = False
    points: list[dict[str, Any]] = field(default_factory=list)
    wave_ranges: list[dict[str, float]] = field(default_factory=list)
    rule_results: list[dict[str, str]] = field(default_factory=list)
    guidelines_hit: list[dict[str, str]] = field(default_factory=list)
    score: float | None = None
    score_coverage: float | None = None
    invalidation_price: float | None = None
    invalidation_rule: str | None = None
    invalidation_reason: str | None = None
    data_quality: str = "ok"
    targets: list[dict[str, Any]] = field(default_factory=list)
    rules_version: str = RULES_VERSION
    current_wave: str = "unknown"
    current_wave_status: str = "developing"
    subwaves: list[dict[str, Any]] = field(default_factory=list)
    position_evidence: list[str] = field(default_factory=list)
    source_rules: str = "TE"
    checklist_verdict: str = ""
    checklist_items: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def guideline_score(
    parts: list[tuple[float, float | None | str]],
) -> tuple[float | None, float | None]:
    """Score и покрытие. None — нет данных, NOT_APPLICABLE не входит в знаменатель."""
    applicable: list[tuple[float, float]] = []
    available: list[tuple[float, float]] = []
    for weight, value in parts:
        if value == "NOT_APPLICABLE":
            continue
        applicable.append((weight, 0.0))
        if value is None:
            continue
        available.append((weight, float(value)))
    applicable_weight = sum(weight for weight, _ in applicable)
    available_weight = sum(weight for weight, _ in available)
    score = (
        sum(weight * value for weight, value in available) / available_weight
        if available_weight > 0
        else None
    )
    coverage = (
        available_weight / applicable_weight if applicable_weight > 0 else None
    )
    return score, coverage
