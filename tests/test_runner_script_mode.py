"""Tests for runner.py --mode script.

Invoked in-process (import runner, call main with patched argv) and captured
with capfd, so there's no dependency on cross-platform subprocess stdout
capture. The runner swaps sys.stdout->sys.stderr internally; capfd captures at
the file-descriptor level, which is what the runner's final real-stdout print
lands on.
"""
import json
import runner as runner_mod


def _invoke(capfd, argv):
    """Run runner.main() with argv patched in; return (parsed_last_stdout_json, stderr)."""
    import sys
    old_argv, old_stdout = sys.argv, sys.stdout
    sys.argv = ["runner.py", *argv]
    try:
        runner_mod.main()
    except SystemExit:
        pass  # _parse_args error path calls sys.exit(2)
    finally:
        sys.argv = old_argv
        sys.stdout = old_stdout  # guard: never leave stdout swapped into the test session
    out, err = capfd.readouterr()
    lines = [l for l in out.strip().splitlines() if l.strip()]
    parsed = json.loads(lines[-1]) if lines else None
    return parsed, err


def test_script_mode_executes_and_returns_ok(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("print('hello from scratch')\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "script", str(script), "-", "-", "null"])
    assert out["status"] == "ok"
    assert out["result"] is None
    assert "hello from scratch" in err


def test_script_mode_no_contract_needed(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("x = 1 + 1\nprint('computed', x)\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "script", str(script), "-", "-", "null"])
    assert out["status"] == "ok"
    assert "computed 2" in err


def test_script_mode_exception_reported(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("raise ValueError('boom')\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "script", str(script), "-", "-", "null"])
    assert out["status"] == "exception"
    assert out["type"] == "ValueError"
    assert "boom" in out["message"]


def test_invalid_mode_rejected(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("pass\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "bogus", str(script), "-", "-", "null"])
    assert out["status"] == "runner_error"
    assert "script" in out["message"]  # lists script as a valid mode now


def test_extract_mode_still_works(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("def run(url, goal, hints=None):\n    return {'status':'ok','data':{'u':url}}\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "extract", str(script), "http://x", "goal", "null"])
    assert out["status"] == "ok"
    assert out["result"]["data"]["u"] == "http://x"


def test_discover_mode_still_works(tmp_path, capfd):
    script = tmp_path / "s.py"
    script.write_text("def discover(seed_url, hints=None):\n    return {'status':'ok','urls':['a','b']}\n", encoding="utf-8")
    out, err = _invoke(capfd, ["--mode", "discover", str(script), "http://x", "-", "null"])
    assert out["status"] == "ok"
    assert out["result"]["urls"] == ["a", "b"]
