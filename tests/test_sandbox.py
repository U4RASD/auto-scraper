"""Unit tests for sandbox explore helpers (path resolution only — real docker runs covered by smoke)."""
from core import sandbox


def test_run_explore_strategy_not_found(tmp_strategies_dir):
    result = sandbox.run_explore_strategy("does_not_exist", "http://x", None)
    assert result == {"status": "not_found", "slug": "does_not_exist"}


def test_explore_contract_exists():
    assert "def discover" in sandbox.EXPLORE_CONTRACT
    assert "urls" in sandbox.EXPLORE_CONTRACT
