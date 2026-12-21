"""Версия аналитики и экрана, фактически загруженных процессом приложения."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from analysis.event_research import code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
WEB_FILES = (
    "web/routers/charts.py", "web/routers/scenario_history.py", "web/routers/replay_journal.py",
    "web/templates/history.html", "web/templates/chart.html", "web/static/chart-data-guard.js",
    "web/static/chart-wave-focus.js",
    "web/static/scenarios-ru.js", "web/static/history-request.js",
    "scenario_journal/fingerprint.py", "scenario_journal/store.py", "scenario_journal/reconstruction.py",
    "market_sessions/known_gaps.py",
)


def runtime_fingerprint() -> str:
    digest = hashlib.sha256(b"investor-replay-runtime-v1\0")
    digest.update(code_fingerprint().encode("ascii"))
    for name in WEB_FILES:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def panel_fingerprint(panel: dict, quality_notes: list[str] | None = None) -> str:
    """Проверяет показанную панель вместе с предупреждениями о данных."""
    raw = json.dumps({"panel": panel, "quality_notes": quality_notes or []},
                     sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# Если файлы изменились после запуска сервера, запись нового выпуска блокируется.
STARTUP_FINGERPRINT = runtime_fingerprint()
