import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# Торгуемые инструменты
SYMBOLS = ["SBER", "GAZP"]

# Таймфрейм
INTERVAL = "1H"

# История для загрузки при старте (дней)
HISTORY_DAYS = 90

# Параметры ATR
ATR_PERIOD = 14
ATR_MULTIPLIER = 0.5  # минимальный размах свинга = ATR_MULTIPLIER × ATR14

# Детектор свингов
LOOKBACK = 7  # окно поиска локальных экстремумов (свечей)

# Волновой анализ TE. Версию поднимать при смене правила или сетки, см. docs/ELLIOTT_WAVE.md
ARCHIVED_E_RULES_VERSION = "TE-2026-12"
RULES_VERSION = "TE-2026-12-guide7"
# Раздельные версии этапа 2. RULES_VERSION остаётся ключом текущей методики.
TE_SOURCE_VERSION = "TE-2026-12"
TE_RULES_VERSION = RULES_VERSION
SEARCH_VERSION = "search-guide7-v3-correction-bounds"
MARKET_DATA_VERSION = "market-data-closed-calendar-v1"
STATISTICAL_PROTOCOL_VERSION = "level-until-event-v1"
DATA_TIMEZONE = "Europe/Moscow"
FIB_RATIOS = (
    0.236, 0.382, 0.500, 0.618, 0.786,
    1.000, 1.272, 1.618, 2.000, 2.618, 4.236,
)
FIB_TOLERANCE = 0.05  # доля длины волны, калибровать только внутри 0.03–0.08
FIB_MIN_WAVE_TICKS = 10
FIB_ATR_TOLERANCE = 0.5
CLUSTER_WIDTH_ATR = 1.0
CLUSTER_MIN_HITS = 2
TICK_SIZE = 0.01
FINE_LOOKBACK = 3
# Параметры вычислительного поиска, не правила TE. Калибровать на этапе E.
MAX_SEARCH_SWINGS = 32
MAX_SKIP_PIVOTS = 5
MAX_HYPOTHESES = 3
PATTERN_PRIORITY = {
    "impulse": 0,
    "leading_diagonal": 1,
    "ending_diagonal": 2,
    "zigzag": 3,
    "double_zigzag": 4,
    "expanded_flat": 5,
    "running_flat": 6,
    "triangle": 7,
    "regular_flat": 8,
    "combination": 9,
}
ISS_TIMEOUT_SEC = 30
ISS_MAX_RETRIES = 3

# Риск-менеджмент
RISK_PERCENT = 0.02  # риск на сделку от капитала
MAX_POSITIONS = 3
CIRCUIT_BREAKER_LOSSES = 3  # стоп после N убытков подряд
MAX_POSITION_PCT = 0.20  # не более 20% капитала в одной позиции

# RSI
RSI_PERIOD = 14

# Бэктестинг
COMMISSION_RATE = 0.0005  # 0.05% за сделку (БКС)
SLIPPAGE_TICKS = 1  # проскальзывание в тиках

# База данных
DB_PATH = BASE_DIR / "data" / "trader.db"

# Веб-интерфейс
WEB_HOST = "127.0.0.1"
WEB_PORT = 8000
APP_HOST = os.getenv("APP_HOST", WEB_HOST)
APP_PORT = int(os.getenv("APP_PORT", str(WEB_PORT)))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
