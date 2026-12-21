"""Старые исследования не смешиваются с результатами новой методики."""
from config import ARCHIVED_E_RULES_VERSION, RULES_VERSION


def require_original_rules() -> None:
    if RULES_VERSION != ARCHIVED_E_RULES_VERSION:
        raise RuntimeError(
            "Исследования E и E.1 сохранены для прежней версии методики. "
            "Запустите исходную версию в отдельной копии; текущий архив не перезаписывается."
        )
