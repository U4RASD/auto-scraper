---
name: autoscraper
description: Run AutoScraper to extract structured data from web pages, discover peer pages on a site, reuse cached scraping strategies in Docker, or debug/patch strategies from run artifacts.
---

# AutoScraper Skill

Use this skill when extracting structured data from URLs, crawling same-type peer pages on a site, or debugging/patching AutoScraper strategies in this repository.

## 1. Quick Preflight

Before the first live scrape in a session, verify the local setup:

1. `.env` (or environment) defines `OPENROUTER_API_KEY`.
2. Docker is running (`docker info >/dev/null`) and `autoscraper-sandbox:latest` is built (`docker image inspect autoscraper-sandbox:latest >/dev/null`).
   - If missing or if `Dockerfile` / `runner.py` changed, build with:
     ```bash
     docker build -t autoscraper-sandbox:latest .
     ```
3. Run commands with `uv run python ...` (or `.venv/bin/python ...`) from the repository root so `.env`, `strategies/`, `memory/`, and `runs/` resolve properly.

## 2. Core CLI Commands

Always redirect or capture **`stdout`** separately from **`stderr`**:
- `stdout` = **only** the final JSON payload.
- `stderr` = progress logs, warnings, and cost summary.
- Non-TTY stdin automatically disables interactive prompts (`ask_user`, iteration-cap extension, batch failure escalation), so commands will never hang.

### Single-page extraction (cache-hit router → strong agent fallback)
```bash
uv run python main.py "<url>" --goal "<what to extract>" > result.json
```

### Single-page extraction with strict ground-truth validation
Write expected fields to a JSON file, then pass `--truth`:
```bash
uv run python main.py "<url>" --goal "<what to extract>" --truth fixtures/<name>.json > result.json
```

### Site discovery + bounded sample extraction (always cap first!)
Always start with `--explore-max` (e.g., `5`) to verify URL quality and pass rate before extracting hundreds of pages:
```bash
uv run python main.py "<seed-url>" \
  --goal "<what to extract>" \
  --explore "<description of target peer pages>" \
  --explore-max 5 > result.json
```

### Zero-LLM batch extraction across a URL list
```bash
uv run python main.py "<seed-url>" --goal "<what to extract>" --urls-file urls.txt > result.json
```
Failed URLs are automatically written to `urls.txt.remaining`.

### Useful flags
- `--hints "<text>"`: pass site quirks, anti-bot notes, or field guidance.
- `--fresh`: isolated debug run (neither reads nor writes `strategies/` or `memory/`).
- `--no-router` / `--no-explore-router`: skip cached strategies and force the strong agent / Explorer.
- `--no-reasoning`: omit reasoning tool fields to save tokens.
- `--silent`: warnings/errors only on stderr.
- `--verbose`: DEBUG logs including agent reasoning on stderr.

Note: `--explore` and `--urls-file` are mutually exclusive (exit code `2`).

## 3. Reading Results & Debugging Failures

- Check exit code (`0` = completed, `1` = seed extraction failed before explore/batch or unhandled startup error such as missing `OPENROUTER_API_KEY`, `2` = CLI flag error) **and** inspect `result.json` (exit code `0` does **not** guarantee success):
  - Seed extraction: `via` (`"router"` or `"strong_agent"`), `success` (on agent runs), `data`, `strategy`, `cost.total_usd`.
  - Explore mode (`--explore`): check `explore.success` (a failed discovery still exits `0` with `explore.success: false`) and `batch.failed`.
  - Batch mode (`--urls-file`): check `batch.passed`, `batch.total`, and `batch.failed`.
  - `run_dir`: path to `runs/<UTC-timestamp>_<host>/`.
- On failure, inspect inside `run_dir`:
  1. `agent_log.md` / `explore_log.md` — turn-by-turn reasoning and tool errors.
  2. `code_iterations/attempt_*.py` & `extractions/iter_*.json` — what code was tried and returned.
  3. `docs/` — raw, uncut HTML and sitemap/discover docs the agent saw.
  4. `costs.json` — token and USD spend breakdown.

## 4. Direct Strategy Testing & Patching (Zero LLM Cost)

Saved strategies live in `strategies/<slug>.py` + `strategies/<slug>.md` (and `<slug>.explore.{py,md}` for discovery).

- **Extraction contract:** `run(url: str, goal: str, hints: dict | None = None) -> dict` returning `{"status": "ok", "data": {...}}` (non-empty dict) or `{"status": "error", "reason": "..."}`. No side effects at import time.
- **Explore contract:** `discover(seed_url: str, hints: dict | None = None) -> dict` returning `{"status": "ok", "urls": [...], "notes": "..."}` or `{"status": "error", "reason": "..."}`.
- **Tool cards:** YAML frontmatter must parse cleanly (single-quote values with reserved YAML characters like `:`, `#`, `|`, `>`).

Run a saved strategy directly in Docker with zero LLM calls:
```bash
uv run python -c '
import json
from core.sandbox import run_strategy
print(json.dumps(run_strategy("<slug>", "<url>", "<goal>"), indent=2))
'
```
