"""Контракт журнала М2. Время без смещения всегда московское."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from market_data.snapshots import local

Text = Annotated[str, Field(min_length=1, max_length=2000)]
Name = Annotated[str, Field(min_length=1, max_length=120)]
Key = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Stock = Literal["SBER", "GAZP"]
Money = Annotated[Decimal, Field(ge=0, max_digits=22, decimal_places=8)]
Lots = Annotated[int, Field(ge=0, le=10**10, strict=True)]
Value = str | bool | int | float | None
Mapping = Annotated[dict[Name, Value], Field(max_length=128)]
Time = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?$")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Source(Record):
    symbol: Stock
    mode: Literal["current", "reconstruction"]
    at: Time | None = None
    bars: int = Field(ge=1, le=10000, strict=True)
    index: bool = False
    liquidity: bool = False
    terms: bool = False
    adjusted: bool = False

    @model_validator(mode="after")
    def check_time(self):
        if (self.mode == "current") != (self.at is None):
            raise ValueError("Дата задаётся только для реконструкции")
        if self.at:
            local(self.at)
        return self


class Signal(Record):
    model: Name
    version: Name
    parameters: Mapping
    direction: Literal["long", "hold", "exit", "observe"]
    horizon: Name
    entry: Text
    exit: Text
    cancel: Text
    valid_until: Time
    features: Mapping
    quality: Text
    source: Text


class Portfolio(Record):
    current_lots: Lots
    desired_lots: Lots
    constraints: Text
    final_lots: Lots
    rubles: Money
    fraction: Decimal = Field(ge=0, le=1, max_digits=12, decimal_places=10)
    conflict: Text

    @model_validator(mode="after")
    def consistent(self):
        if (self.final_lots == 0) != (self.rubles == 0) or (self.final_lots == 0) != (self.fraction == 0):
            raise ValueError("Для пустой позиции сумма и доля нулевые, для остальных положительные")
        return self


class Card(Record):
    signals: list[Signal] = Field(min_length=1, max_length=16)
    portfolio: Portfolio | None = None

    @model_validator(mode="after")
    def unique_signals(self):
        keys = [(s.model, s.version, tuple(sorted(s.parameters.items()))) for s in self.signals]
        if len(set(keys)) != len(keys):
            raise ValueError("Повтор модели с той же версией и параметрами")
        for signal in self.signals:
            local(signal.valid_until)
        return self


class Issue(Card):
    kind: Literal["issue"]
    data: Source
    experiment: Key | None = None


class Revision(Card):
    kind: Literal["revision"]
    reason: Text


class Allocation(Portfolio):
    kind: Literal["portfolio"]


class Decision(Record):
    kind: Literal["decision"]
    action: Literal["accept", "reject", "defer", "modify", "unanswered"]
    comment: str = Field(max_length=2000)
    change: Text | None = None

    @model_validator(mode="after")
    def change_required(self):
        if (self.action == "modify") != (self.change is not None):
            raise ValueError("Опишите изменение только при выборе «Изменить»")
        return self


class Execution(Record):
    """Самостоятельная ручная запись об уже состоявшемся исполнении."""
    kind: Literal["execution"]
    reference: Name
    occurred: Time
    side: Literal["buy", "sell"]
    shares: int = Field(gt=0, le=10**12, strict=True)
    price: Money
    expenses: Money
    comment: str = Field(max_length=2000)
    corrects: Key | None = None


class Observation(Record):
    at: Time
    price: Money


class Outcome(Record):
    kind: Literal["outcome"]
    rules: Name
    status: Literal["open", "cancelled", "expired", "completed"]
    prices: list[Observation] = Field(max_length=512)
    expenses: Money | None
    result: Text | None
    reason: Text

    @model_validator(mode="after")
    def complete(self):
        times = [local(o.at) for o in self.prices]
        if times != sorted(set(times)) or any(o.price <= 0 for o in self.prices):
            raise ValueError("Цены должны быть положительными и идти в порядке времени")
        if self.status == "completed" and (not self.prices or not self.result or self.expenses is None):
            raise ValueError("Для завершения нужны цены, расходы и результат")
        return self


class Period(Record):
    name: Name
    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self):
        if self.start > self.end:
            raise ValueError("Перепутаны границы периода")
        return self


class Experiment(Record):
    kind: Literal["experiment"]
    idea: Text
    code: Name
    universe_on: date
    symbols: list[Stock] = Field(min_length=1, max_length=2)
    parameters: Mapping
    cost_model: Text
    periods: list[Period] = Field(min_length=1, max_length=32)
    metrics: list[Name] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def distinct(self):
        if len(set(self.symbols)) != len(self.symbols) or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Список содержит повторы")
        return self


class Attempt(Record):
    kind: Literal["attempt"]
    code: Name
    parameters: Mapping
    status: Literal["finished", "failed", "stopped"]
    metrics: Mapping
    note: Text


class Admission(Record):
    kind: Literal["admission"]
    verdict: Literal["pending", "research", "rejected", "admitted"]
    reason: Text


class Command(Record):
    job: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.:-]{8,100}$")]
    previous: Key | None = None
    body: Annotated[Issue | Revision | Allocation | Decision | Execution | Outcome | Experiment | Attempt | Admission,
                    Field(discriminator="kind")]

    @model_validator(mode="after")
    def root_or_append(self):
        if (self.body.kind in {"issue", "experiment"}) != (self.previous is None):
            raise ValueError("Укажите последнюю запись для продолжения истории")
        return self
