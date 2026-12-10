"""Pytest fixtures for AutoScraper tests."""
from pathlib import Path

import pytest


@pytest.fixture
def tmp_strategies_dir(tmp_path, monkeypatch):
    """Point STRATEGIES_DIR to a temp dir for the duration of the test."""
    d = tmp_path / "strategies"
    d.mkdir()
    monkeypatch.setattr("config.STRATEGIES_DIR", d)
    monkeypatch.setattr("core.memory_manager.STRATEGIES_DIR", d)
    monkeypatch.setattr("core.sandbox.STRATEGIES_DIR", d)
    return d


@pytest.fixture
def tmp_memory_dir(tmp_path, monkeypatch):
    """Point MEMORY_DIR to a temp dir for the duration of the test."""
    d = tmp_path / "memory"
    d.mkdir()
    monkeypatch.setattr("config.MEMORY_DIR", d)
    monkeypatch.setattr("core.memory_manager.MEMORY_DIR", d)
    return d
