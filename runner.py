"""Sandbox entrypoint. Loads a strategy file and invokes either run() or discover().

Usage:
    python runner.py [--mode {extract,discover,script}] <strategy_path> <url> <goal> [<hints_json>]

`--mode extract` (default): calls `run(url, goal, hints)`.
`--mode discover`:          calls `discover(seed_url=url, hints)`. `goal` is accepted but ignored.
`--mode script`:            executes the file as a plain script — no run()/discover()
                            contract. Importing the module already runs its top-level
                            code; whatever it prints is captured to stderr and returned
                            as `logs`. `url`/`goal` are accepted but ignored. For ad-hoc
                            probing/debugging only, never for saved strategies.

Writes a single JSON object to stdout describing the outcome.
Anything the strategy itself prints is captured to stderr instead.
"""
import importlib.util
import json
import sys
import traceback


def _load_strategy(path: str):
    spec = importlib.util.spec_from_file_location("strategy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_args(argv: list[str]) -> tuple[str, str, str, str, str]:
    mode = "extract"
    positional: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--mode":
            if i + 1 >= len(argv):
                raise ValueError("--mode requires a value")
            mode = argv[i + 1]
            i += 2
            continue
        positional.append(a)
        i += 1
    if mode not in ("extract", "discover", "script"):
        raise ValueError(f"invalid --mode {mode!r}; must be extract, discover, or script")
    if len(positional) < 3:
        raise ValueError("usage: runner.py [--mode M] <path> <url> <goal> [hints_json]")
    strategy_path, url, goal = positional[0], positional[1], positional[2]
    hints_json = positional[3] if len(positional) > 3 else "null"
    return mode, strategy_path, url, goal, hints_json


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    try:
        mode, strategy_path, url, goal, hints_json = _parse_args(sys.argv[1:])
    except ValueError as e:
        print(json.dumps({"status": "runner_error", "message": str(e)}))
        sys.exit(2)

    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    try:
        hints = json.loads(hints_json)
        if mode == "script":
            # No contract: executing the module (import) runs its top-level code.
            # Anything it prints has already gone to stderr (captured as logs).
            # There is no return value — the result is None by design.
            _load_strategy(strategy_path)
            sys.stdout = real_stdout
            print(json.dumps({"status": "ok", "result": None}))
            return

        mod = _load_strategy(strategy_path)
        if mode == "extract":
            if not hasattr(mod, "run"):
                sys.stdout = real_stdout
                print(json.dumps({"status": "contract_error", "message": "strategy missing run() function"}))
                return
            result = mod.run(url, goal, hints=hints)
        else:  # discover
            if not hasattr(mod, "discover"):
                sys.stdout = real_stdout
                print(json.dumps({"status": "contract_error", "message": "explore strategy missing discover() function"}))
                return
            result = mod.discover(url, hints=hints)

        sys.stdout = real_stdout
        print(json.dumps({"status": "ok", "result": result}))
    except Exception as e:
        sys.stdout = real_stdout
        print(json.dumps({
            "status": "exception",
            "type": type(e).__name__,
            "message": str(e),
            "traceback": traceback.format_exc(),
        }))


if __name__ == "__main__":
    main()
