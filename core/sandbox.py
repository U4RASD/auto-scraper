"""Docker-backed sandbox for running scraper strategies.

A strategy is a Python file exposing a single function:

    def run(url: str, goal: str, hints: dict | None = None) -> dict

It returns a freeform dict — the agent decides shape per goal. The sandbox
captures stdout/stderr, enforces a wall-clock timeout, and surfaces
exceptions back as structured outcomes.
"""
import json
import subprocess
import tempfile
import uuid
from pathlib import Path

from config import SANDBOX_IMAGE, SANDBOX_TIMEOUT_SECONDS, STRATEGIES_DIR

STRATEGY_CONTRACT = """\
Every strategy file must define exactly:

    def run(url: str, goal: str, hints: dict | None = None) -> dict

Return one of exactly these two shapes. This is required, not a suggestion:
    {"status": "ok",    "data": {...}}
    {"status": "error", "reason": "human-readable why"}

Every field you extract goes INSIDE "data", and "data" must be a JSON
object. Do not put extracted fields beside it at the top level, and do
not return a list or a string as "data" — it is rejected, not reshaped
for you. The caller only ever reads "data", so a strategy that returns
its fields anywhere else is treated as having extracted nothing, and is
rejected every time it is reused later — even though its code works.

"data" must contain at least one non-empty value. Returning status "ok"
with an empty or missing "data" is a failed extraction, not a success;
say {"status": "error", "reason": "..."} instead.

The file must not execute anything at import time (no module-level test
calls or prints). The runner imports the file before calling run(); a
top-level invocation runs the whole extraction twice per sandbox run.

The runtime has these libraries pre-installed: httpx, requests,
beautifulsoup4, lxml, parsel, selectolax, playwright (chromium).
The function runs inside a Linux container with full network access and
a wall-clock timeout. Be defensive: handle network errors, return
{"status": "error", ...} rather than raising when the failure is expected.
"""

EXPLORE_CONTRACT = """\
Every explore strategy file must define exactly:

    def discover(seed_url: str, hints: dict | None = None) -> dict

Returns one of:
    {"status": "ok",    "urls": ["...", "..."], "notes": "optional"}
    {"status": "error", "reason": "human-readable why"}

The runtime has these libraries pre-installed: httpx, requests,
beautifulsoup4, lxml, parsel, selectolax, playwright (chromium).
The function runs inside a Linux container with full network access and
a wall-clock timeout.

Network requests inside discover() are for FINDING urls — fetching listing
pages, sitemaps, section hubs. Never re-fetch candidate urls you already
found in order to check them: per-candidate filtering must be free
(string/regex checks in memory). Candidate validation happens outside
discover() — the caller samples the list with the real extraction strategy.

The file must not execute anything at import time (no module-level test
calls or prints). The runner imports the file before calling discover();
a top-level invocation runs the whole crawl twice per sandbox run.

Respect robots.txt intent where reasonable; the explorer is expected to
avoid hammering a single host in a tight loop.
"""


def _force_remove_container(name: str) -> None:
    """Best-effort kill+remove of a sandbox container by name."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", name],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (subprocess.SubprocessError, OSError):
        pass


def _parse_runner_output(stdout: str) -> dict | None:
    """The runner prints exactly one JSON object (its outcome) as the final
    real-stdout line. Scan from the end for the last line that parses as a JSON
    *object*, so a stray direct fd-1 write from strategy code (or a trailing
    blank line) can't shadow the result or crash the caller with a non-dict."""
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _docker_run(
    strategy_host_path: Path,
    url: str,
    goal: str,
    hints: dict | None,
    mode: str = "extract",
    timeout: int | None = None,
) -> dict:
    """Mount the strategy's directory read-only and invoke the runner.

    ``timeout`` overrides the wall-clock limit for this call; it defaults to
    ``SANDBOX_TIMEOUT_SECONDS`` so existing callers are unchanged.
    """
    timeout = SANDBOX_TIMEOUT_SECONDS if timeout is None else timeout
    host_dir = strategy_host_path.parent.resolve()
    container_path = f"/strategies/{strategy_host_path.name}"
    container_name = f"autoscraper_{uuid.uuid4().hex[:16]}"
    cmd = [
        "docker", "run", "--rm", "--name", container_name,
        "-e", "PYTHONIOENCODING=utf-8:backslashreplace",
        "-e", "PYTHONUTF8=1",
        "-v", f"{host_dir}:/strategies:ro",
        SANDBOX_IMAGE,
        "--mode", mode,
        container_path, url, goal, json.dumps(hints) if hints is not None else "null",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        # subprocess.run only kills the `docker` client on timeout; the container
        # it launched keeps running. Force-remove it so it doesn't leak.
        _force_remove_container(container_name)
        return {
            "status": "timeout",
            "timeout_seconds": timeout,
            "logs": (e.stderr or "") if isinstance(e.stderr, str) else "",
        }

    logs = proc.stderr or ""

    result = _parse_runner_output(proc.stdout)
    if result is None:
        return {
            "status": "container_error",
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "logs": logs,
        }

    result["logs"] = logs
    result["exit_code"] = proc.returncode
    result["logs_empty"] = not logs.strip()
    result["stderr_bytes"] = len(logs.encode("utf-8"))
    return result


def _run_inline_script(
    code: str,
    prefix: str,
    url: str,
    goal: str,
    hints: dict | None,
    *,
    path: Path | None = None,
    **docker_kwargs,
) -> dict:
    """Write ``code`` to ``path`` (or a temporary file) and execute in Docker."""
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        return _docker_run(path, url, goal, hints, **docker_kwargs)
    with tempfile.TemporaryDirectory(prefix="autoscraper_scratch_") as td:
        p = Path(td) / f"{prefix}_{uuid.uuid4().hex[:8]}.py"
        p.write_text(code, encoding="utf-8")
        return _docker_run(p, url, goal, hints, **docker_kwargs)


def run_strategy(slug: str, url: str, goal: str, hints: dict | None = None) -> dict:
    """Run an already-saved strategy by slug (filename without .py)."""
    path = STRATEGIES_DIR / f"{slug}.py"
    if not path.exists():
        return {"status": "not_found", "slug": slug}
    return _docker_run(path, url, goal, hints)


def run_code(
    code: str,
    url: str,
    goal: str,
    hints: dict | None = None,
    path: Path | None = None,
) -> dict:
    """Run ad-hoc strategy code without saving it as a permanent strategy.

    If `path` is given, the code is written there (caller controls naming and
    location). Otherwise it goes to a temp dir that is deleted after the run.
    """
    return _run_inline_script(code, "attempt", url, goal, hints, path=path)


def run_explore_strategy(slug: str, seed_url: str, hints: dict | None = None) -> dict:
    """Run an already-saved explore strategy by slug."""
    path = STRATEGIES_DIR / f"{slug}.explore.py"
    if not path.exists():
        return {"status": "not_found", "slug": slug}
    return _docker_run(path, seed_url, "-", hints, mode="discover")


def run_discover_code(
    code: str,
    seed_url: str,
    hints: dict | None = None,
    path: Path | None = None,
) -> dict:
    """Run ad-hoc explore code without saving. `discover()` contract applies.

    If `path` is given, the caller controls the file location. Otherwise the code
    goes to a temp dir that is deleted after the run.
    """
    return _run_inline_script(
        code, "explore", seed_url, "-", hints, path=path, mode="discover"
    )


def run_scratch_code(
    code: str,
    timeout: int | None = None,
    path: Path | None = None,
) -> dict:
    """Run a contract-free script in the sandbox (--mode script).

    Unlike run_code/run_discover_code there is no run()/discover() contract: the
    script just executes, and whatever it prints comes back as ``logs``. For
    ad-hoc probing/debugging only — the result carries no data and must never be
    treated as validation. Runs in the same Docker sandbox with a wall-clock
    ``timeout`` (defaults to the standard sandbox timeout).
    """
    return _run_inline_script(
        code, "scratch", "-", "-", None, path=path, mode="script", timeout=timeout
    )
