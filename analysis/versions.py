"""Раздельные версии методики, поиска, данных и протокола.

Отпечаток конкретного среза хранится отдельно и не подменяет версию политики.
Архивным результатам неизвестная версия не присваивается задним числом.
"""
from __future__ import annotations

from config import (
    ARCHIVED_E_RULES_VERSION,
    DATA_TIMEZONE,
    MARKET_DATA_VERSION,
    RULES_VERSION,
    SEARCH_VERSION,
    STATISTICAL_PROTOCOL_VERSION,
    TE_RULES_VERSION,
    TE_SOURCE_VERSION,
)

UNKNOWN_ARCHIVE_VERSION = "UNKNOWN"


def current_versions() -> dict[str, str]:
    return {
        "te_source_version": TE_SOURCE_VERSION,
        "te_rules_version": TE_RULES_VERSION,
        "rules_version": RULES_VERSION,
        "search_version": SEARCH_VERSION,
        "market_data_version": MARKET_DATA_VERSION,
        "statistical_protocol_version": STATISTICAL_PROTOCOL_VERSION,
        "timezone": DATA_TIMEZONE,
    }


def archive_versions(*, stored_rules: str | None = None) -> dict[str, str]:
    rules = stored_rules or ARCHIVED_E_RULES_VERSION
    return {
        "te_source_version": UNKNOWN_ARCHIVE_VERSION,
        "te_rules_version": rules,
        "rules_version": rules,
        "search_version": UNKNOWN_ARCHIVE_VERSION,
        "market_data_version": UNKNOWN_ARCHIVE_VERSION,
        "statistical_protocol_version": UNKNOWN_ARCHIVE_VERSION,
        "timezone": UNKNOWN_ARCHIVE_VERSION,
        "archive": True,
    }


def cache_version_token() -> str:
    versions = current_versions()
    return "|".join(
        versions[key]
        for key in (
            "te_source_version",
            "te_rules_version",
            "search_version",
            "market_data_version",
            "statistical_protocol_version",
        )
    )
