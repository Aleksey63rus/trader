"""Русские подписи для экрана. Внутренние ключи API не меняются."""
from __future__ import annotations

ROLE = {
    "primary": "Основной сценарий",
    "alternate": "Другой возможный сценарий",
    "rejected": "Непрошедший вариант",
}
STATUS = {
    "developing": "Формирующаяся разметка",
    "complete": "Завершённая форма разметки",
    "invalid": "Сценарий отменён",
    "unlabeled": "Подходящая модель пока не найдена",
}
PATTERN = {
    "impulse": "импульс",
    "leading_diagonal": "начальная диагональ",
    "ending_diagonal": "конечная диагональ",
    "zigzag": "зигзаг",
    "double_zigzag": "двойной зигзаг",
    "expanded_flat": "расширенная плоскость",
    "running_flat": "убегающая плоскость",
    "regular_flat": "обычная плоскость",
    "triangle": "треугольник",
    "combination_candidate": "сочетание коррекций",
    "complex_zigzag": "сложный зигзаг",
    "double_three": "двойная тройка",
    "triple_three": "тройная тройка",
}
DIRECTION = {"UP": "рост", "DOWN": "снижение", "up": "рост", "down": "снижение"}
RESULT = {
    "PASS": "признак совпал",
    "FAIL": "признак не совпал",
    "UNKNOWN": "Недостаточно данных для проверки",
    "NOT_APPLICABLE": "Этот признак к сценарию не относится",
}
OUTCOME = {
    "target_first": "Цена достигла цели раньше отмены",
    "invalidated": "Сценарий отменён",
    "expired": "Срок прогноза истёк",
    "ambiguous": "Невозможно определить порядок событий",
    "pending": "Наблюдение продолжается",
    "already_reached": "Цель достигнута до расчёта",
    "no_target": "Цель отсутствует",
    "completed_structure": "Завершённая форма разметки",
    "unlabeled": "Подходящая модель пока не найдена",
}
GUIDELINE = {
    "fib_cluster": "ориентир Фибоначчи",
    "alternation": "чередование волн",
    "channel": "канал",
    "oscillator": "осциллятор",
    "volume": "объём",
    "htf_alignment": "Что показывает недельный график",
}
NAMES = {
    "ABRD": "Абрау-Дюрсо",
    "DELI": "Делимобиль",
    "GAZP": "Газпром",
    "GEMC": "Юнайтед Медикал Груп",
    "IMOEX": "Индекс Мосбиржи",
    "IMOEX2": "Индекс Мосбиржи всех сессий",
    "IMOEXF": "Фьючерс на индекс Мосбиржи",
    "KAZT": "КуйбышевАзот",
    "LKOH": "Лукойл",
    "MGNT": "Магнит",
    "MTLR": "Мечел",
    "NLMK": "НЛМК",
    "NVTK": "Новатэк",
    "OZON": "Озон",
    "OZPH": "Озон Фармацевтика",
    "ROSN": "Роснефть",
    "SAGO": "Самараэнерго",
    "SBER": "Сбербанк",
    "SMLT": "Самолёт",
    "T": "Т-Технологии",
    "TGKA": "ТГК-1",
    "VSEH": "ВИ.ру",
    "X5": "Корпоративный центр ИКС 5",
    "YDEX": "Яндекс",
}


def role_ru(value: str | None) -> str:
    return ROLE.get(str(value), "Сценарий")


def status_ru(value: str | None) -> str:
    return STATUS.get(str(value), "Состояние не определено")


def pattern_ru(value: str | None) -> str:
    return PATTERN.get(str(value), "модель")


def direction_ru(value: str | None) -> str:
    return DIRECTION.get(str(value), "направление не определено")


def result_ru(value: str | None) -> str:
    return RESULT.get(str(value), "Недостаточно данных для проверки")


def instrument_name(symbol: str) -> str:
    return NAMES.get(symbol.upper(), symbol.upper())
