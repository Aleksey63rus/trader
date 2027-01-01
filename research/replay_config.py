"""Версия протокола и отдельный локальный каталог H13."""
from market_data.snapshots import ROOT,digest

HOME = ROOT/"data/research/replay_20270101"
PROTOCOL = "e567a3e784bbe7e40d775738f2f7178de35b5405e40f6f289cd8cd6344bcbe09"
LATEST = ("2026-12-28","2026-12-29","2026-12-30")


def check():
    if digest((ROOT/"docs/REPLAY_PROTOCOL.md").read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Изменён протокол H13")
