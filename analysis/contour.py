"""Рабочий контур анализа и хранилище ранее загруженных инструментов.

Активный список один. Остальные имена остаются в хранилище: их базы
не удаляются, архивное чтение сохраняется, рабочий анализ закрыт.
"""
from __future__ import annotations

ACTIVE_SYMBOLS = ("SBER", "GAZP", "IMOEX2")
STORED_SYMBOLS = (
    "ABRD", "DELI", "GAZP", "GEMC", "IMOEX2", "IMOEXF", "KAZT", "LKOH",
    "MGNT", "MTLR", "NLMK", "NVTK", "OZON", "OZPH", "ROSN", "SAGO",
    "SBER", "SMLT", "T", "TGKA", "VSEH", "X5", "YDEX",
)
FROZEN_SYMBOLS = tuple(name for name in STORED_SYMBOLS if name not in ACTIVE_SYMBOLS)
ARCHIVE_STAGE_E_SYMBOLS = ("SBER", "IMOEX")
FROZEN_DETAIL = (
    "Инструмент снят с рабочего контура. База сохранена. "
    "Архивное чтение доступно отдельно и не запускает волновой анализ."
)


def normalize_contour_symbol(symbol: str) -> str:
    return str(symbol or "").strip().upper()


def is_active(symbol: str) -> bool:
    return normalize_contour_symbol(symbol) in ACTIVE_SYMBOLS


def is_stored(symbol: str) -> bool:
    return normalize_contour_symbol(symbol) in STORED_SYMBOLS


def is_frozen(symbol: str) -> bool:
    code = normalize_contour_symbol(symbol)
    return code in FROZEN_SYMBOLS


def require_active(symbol: str) -> str:
    code = normalize_contour_symbol(symbol)
    if code not in ACTIVE_SYMBOLS:
        raise ValueError(FROZEN_DETAIL if code in STORED_SYMBOLS else "Этого инструмента нет в рабочем списке.")
    return code
