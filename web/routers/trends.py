"""М3 обрабатывается отдельно от фонового расчёта волн."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from trend_models.service import overview, record
from web.routers.journal import checked, local_request, path_for
from web.routers.m1 import home

router = APIRouter(prefix="/api/m3", tags=["trend-models"], dependencies=[Depends(local_request)])


class SaveComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: Literal["SBER", "GAZP"]
    day: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    proof: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.get("")
def daily(day: str | None = None) -> dict:
    with checked():
        return overview(home(), day=day)


@router.post("/record")
def save(request: SaveComparison) -> dict:
    with checked():
        return record(path_for("work"), home(), request.symbol, request.day, request.proof)
