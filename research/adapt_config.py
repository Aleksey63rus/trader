"""Версия локального выпуска H9. Импорт без подключения рыночных архивов."""
from market_data.snapshots import ROOT

HOME = ROOT/"data/research/adapt_20261231"
PROTOCOL = "9922654b5339f201c9a8031111bc20f25a9ecef155ea6e1c96ef3a5b394a7f6b"
EXTRA = {"after":("Пробой последним · одно место","blend"),
         "afterBuy":("Пробой последним · покупки","buy"),
         "afterFocus":("Пробой последним · покупки с фильтрами","focused")}
