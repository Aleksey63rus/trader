"""Проверки записывают журнал только в собственный временный каталог."""
import pytest


@pytest.fixture(autouse=True)
def isolated_scenario_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("INVESTOR_JOURNAL_PATH", str(tmp_path / "investor-test-journal.sqlite"))
