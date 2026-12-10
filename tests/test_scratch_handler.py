"""Tests for the Explorer run_scratch_code handler (truncation, probe-only framing,
disk save) — with run_scratch_code monkeypatched so no Docker is needed."""
from pathlib import Path
import core.explorer as explorer_mod
from core.explorer import Explorer
from config import SCRATCH_OUTPUT_CHAR_LIMIT


def _make(run_dir: Path) -> Explorer:
    exp = object.__new__(Explorer)
    exp.run_dir = run_dir
    exp.scratch_n = 0
    (run_dir / "scratch").mkdir(parents=True, exist_ok=True)
    return exp


def test_truncates_long_logs(tmp_path, monkeypatch):
    big = "A" * (SCRATCH_OUTPUT_CHAR_LIMIT + 500)
    monkeypatch.setattr(explorer_mod, "run_scratch_code",
                        lambda **k: {"status": "ok", "logs": big, "exit_code": 0})
    r = _make(tmp_path)._tool_run_scratch_code("print('x')")
    assert len(r["logs"]) == SCRATCH_OUTPUT_CHAR_LIMIT
    assert r["logs_truncated"] is True
    assert "not validation" in r["note"]


def test_short_logs_not_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr(explorer_mod, "run_scratch_code",
                        lambda **k: {"status": "ok", "logs": "short", "exit_code": 0})
    r = _make(tmp_path)._tool_run_scratch_code("print('x')")
    assert r["logs"] == "short"
    assert r["logs_truncated"] is False


def test_saves_result_json_to_disk(tmp_path, monkeypatch):
    # The handler passes no path, so the exec .py is written to an auto-cleaned
    # temp dir inside the sandbox (not the run dir); only the .json result is
    # persisted under the run dir.
    def fake(code, timeout=None, path=None):
        return {"status": "ok", "logs": "hi", "exit_code": 0}
    monkeypatch.setattr(explorer_mod, "run_scratch_code", fake)
    exp = _make(tmp_path)
    exp._tool_run_scratch_code("print('probe')")
    assert (tmp_path / "scratch" / "scratch_1.json").exists()


def test_scratch_counter_increments(tmp_path, monkeypatch):
    def fake(code, timeout=None, path=None):
        return {"status": "ok", "logs": "", "exit_code": 0}
    monkeypatch.setattr(explorer_mod, "run_scratch_code", fake)
    exp = _make(tmp_path)
    exp._tool_run_scratch_code("a")
    exp._tool_run_scratch_code("b")
    assert exp.scratch_n == 2
    assert (tmp_path / "scratch" / "scratch_2.json").exists()


def test_result_carries_no_data_field(tmp_path, monkeypatch):
    # probe-only: the returned dict must not surface anything citable as data
    monkeypatch.setattr(explorer_mod, "run_scratch_code",
                        lambda **k: {"status": "ok", "logs": "hi", "exit_code": 0, "result": {"urls": ["sneaky"]}})
    r = _make(tmp_path)._tool_run_scratch_code("x")
    assert "result" not in r and "urls" not in r and "data" not in r
