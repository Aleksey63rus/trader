"""
Адаптер совместимости. Рабочий контракт — WaveCount, правила считает impulse_te.
Отдельного второго валидатора импульса здесь нет.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from analysis.impulse_te import evaluate_impulse, search_impulses
from analysis.models import WaveCount
from analysis.rules_te import retracement_ratio
from analysis.swing_detector import SwingPoint
from config import FIB_TOLERANCE, RULES_VERSION


@dataclass
class FibRatios:
    wave2_retracement: float
    wave3_extension: float
    wave4_retracement: float
    wave5_vs_wave1: float


@dataclass
class ImpulseWave:
    direction: str
    points: list[SwingPoint]
    fib_ratios: FibRatios
    confidence_score: float
    violations: list[str] = field(default_factory=list)
    status: str = "complete"
    structure_confirmed: bool = False
    overlap_exception: bool = False
    truncated: bool = False
    score: float | None = None
    score_coverage: float | None = None

    @property
    def wave_lengths(self) -> dict[str, float]:
        p = self.points
        return {
            "W1": abs(p[1].price - p[0].price),
            "W2": abs(p[2].price - p[1].price),
            "W3": abs(p[3].price - p[2].price),
            "W4": abs(p[4].price - p[3].price),
            "W5": abs(p[5].price - p[4].price),
        }

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "confidence_score": self.confidence_score,
            "score": self.score,
            "score_coverage": self.score_coverage,
            "status": self.status,
            "structure_confirmed": self.structure_confirmed,
            "rules_version": RULES_VERSION,
            "points": [
                {
                    "idx": p.idx,
                    "confirmed_idx": p.confirmed_idx,
                    "price": p.price,
                    "kind": p.kind,
                }
                for p in self.points
            ],
            "violations": list(self.violations),
        }


def _ratios(points: list[SwingPoint]) -> FibRatios:
    w1 = abs(points[1].price - points[0].price) or 1e-12
    w3 = abs(points[3].price - points[2].price) or 1e-12
    w2 = retracement_ratio(points[0].price, points[1].price, points[2].price) or 0.0
    w4 = retracement_ratio(points[2].price, points[3].price, points[4].price) or 0.0
    return FibRatios(
        wave2_retracement=round(w2, 4),
        wave3_extension=round(abs(points[3].price - points[2].price) / w1, 4),
        wave4_retracement=round(w4, 4),
        wave5_vs_wave1=round(abs(points[5].price - points[4].price) / w1, 4),
    )


def count_to_impulse(count: WaveCount, swings: list[SwingPoint]) -> ImpulseWave | None:
    if len(count.points) != 6 or count.status != "complete" or count.overlap_exception:
        return None
    by_idx = {p.idx: p for p in swings}
    points = []
    for item in count.points:
        point = by_idx.get(int(item["idx"]))
        if point is None:
            point = SwingPoint(
                idx=int(item["idx"]),
                timestamp=item.get("timestamp"),
                price=float(item["price"]),
                kind=item["kind"],
                confirmed_idx=item.get("confirmed_idx"),
            )
        points.append(point)
    violations = [rule["rule"] for rule in count.rule_results if rule["result"] == "FAIL"]
    score = count.score
    return ImpulseWave(
        direction=count.direction,
        points=points,
        fib_ratios=_ratios(points),
        # Совместимое поле старого бэктеста. None остаётся в score и не является вероятностью.
        confidence_score=0.0 if score is None else float(score),
        violations=violations,
        status=count.status,
        structure_confirmed=count.structure_confirmed,
        overlap_exception=count.overlap_exception,
        truncated=count.truncated,
        score=count.score,
        score_coverage=count.score_coverage,
    )


def _check_window(pts: list[SwingPoint], tol: float = FIB_TOLERANCE) -> ImpulseWave | None:
    """Проверка ровно шести точек тем же валидатором TE. tol оставлен для старых вызовов."""
    del tol
    count = evaluate_impulse(pts, pts, None, developing_tail=False, fine_swings=None)
    if count is None or count.status != "complete" or count.overlap_exception:
        return None
    return count_to_impulse(count, pts)


def find_impulse(
    swings: list[SwingPoint],
    fib_tolerance: float = FIB_TOLERANCE,
) -> list[ImpulseWave]:
    """Завершённые импульсы. Поиск и правила — общие с WaveCount."""
    del fib_tolerance
    found = search_impulses(swings, None)
    waves: list[ImpulseWave] = []
    for count in found:
        wave = count_to_impulse(count, swings)
        if wave is not None:
            waves.append(wave)
    waves.sort(key=lambda item: item.confidence_score, reverse=True)
    return waves


find_impulses = find_impulse
