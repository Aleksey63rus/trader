"""Старые исследования не смешиваются с результатами новой методики."""
from pathlib import Path

from config import ARCHIVED_E_RULES_VERSION, RULES_VERSION


def require_original_rules() -> None:
    if RULES_VERSION != ARCHIVED_E_RULES_VERSION:
        raise RuntimeError(
            "Исследования E и E.1 сохранены для прежней версии методики. "
            "Запустите исходную версию в отдельной копии; текущий архив не перезаписывается."
        )


def require_archive_write(destination: Path, original: Path) -> None:
    """Текущая методика пишет только в отдельный каталог. Исходный архив закрыт."""
    if destination.resolve() == original.resolve():
        require_original_rules()
        return
    if RULES_VERSION == ARCHIVED_E_RULES_VERSION:
        raise RuntimeError("Отдельный пересчёт нужен для текущей методики, а не для архивной версии.")
