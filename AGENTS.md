# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor, OpenCode, Antigravity, Gemini CLI, etc.) operating AutoScraper or working on this repository.

## What This Project Is

AutoScraper is an agentic web scraper that **learns** how to scrape a site once (a strong LLM agent writes Python inside a Playwright-equipped Docker sandbox, validates it, and saves it), then **reuses** that strategy cheaply (a moderate LLM router picks a saved strategy from YAML frontmatter and executes it in the sandbox). Everything learned is stored as plain files in `strategies/` and `memory/` — no database.

- For end-user overview and full CLI reference, see [`README.md`](README.md).
- For running AutoScraper from inside a coding agent (workflows, prompt recipes, non-interactive contract), see [`docs/coding-agents.md`](docs/coding-agents.md) and [`.agents/skills/autoscraper/SKILL.md`](.agents/skills/autoscraper/SKILL.md).
- For module map, diagrams, and design invariants, see [`docs/architecture.md`](docs/architecture.md).

---

## Operating AutoScraper as a Tool

### Setup & Sandbox Image

```bash
# 1. Python environment (3.10+; 3.13 recommended)
uv venv --python 3.13
uv pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env  # set OPENROUTER_API_KEY

# 3. Build the Docker sandbox image (required before any real scrape)
# Rebuild whenever Dockerfile or runner.py changes — the container runs its
# baked-in copy of runner.py, not your working tree.
docker build -t autoscraper-sandbox:latest .
```

### Non-Interactive CLI Contract

- **`stdout`** is strictly a single JSON object (the final run payload). Redirect it (`> result.json`) or parse it directly.
- **`stderr`** carries progress logs, warnings, `--verbose` reasoning, and the cost summary line.
- **Non-TTY `stdin`** automatically disables interactive prompts (`ask_user`, iteration-cap extension, batch escalation), so commands will not hang in agent shells.
- **Always inspect the JSON payload** rather than relying on exit code `0` alone: a failed single-page run exits `0` with `"success": false`, a failed `--explore` discovery exits `0` with `explore.success: false`, and `--urls-file` / `--explore` batch failures appear in `batch.failed`. Exit code `1` occurs when seed extraction fails before `--explore`/`--urls-file` (or on unhandled startup errors like a missing `OPENROUTER_API_KEY`).

### Common Commands

```bash
# Single page (router fast-path -> strong agent fallback)
uv run python main.py "<url>" --goal "<what to extract>" > result.json

# With strict ground-truth fixture
uv run python main.py "<url>" --goal "<...>" --truth fixtures/books_toscrape_smoke.json > result.json

# Explore peer pages — ALWAYS start with --explore-max on unfamiliar sites
uv run python main.py "<seed-url>" --goal "<...>" --explore "other product pages" --explore-max 5 > result.json

# Zero-LLM batch extraction across a list of URLs
uv run python main.py "<seed-url>" --goal "<...>" --urls-file urls.txt > result.json

# Isolated debug run (reads/writes no persistent strategies or memory)
uv run python main.py "<url>" --goal "<...>" --fresh --verbose > result.json
```

---

## Developing & Contributing

### Running Tests

```bash
uv run pytest -q                                # full test suite
uv run pytest tests/test_docs.py -q             # one file
uv run pytest tests/test_docs.py::test_name -q  # one test
uv run pytest -k grep -q                        # by keyword
```

The test suite mocks Docker and OpenRouter, so it needs neither. It does require `OPENROUTER_API_KEY` to be set (via `.env` or environment) because `config.py` reads `os.environ["OPENROUTER_API_KEY"]` at import time.

### Architecture Summary

Two entry paths orchestrated in `main.py`:

- **Cache hit (`core/router.py`)** — Moderate model reads only the YAML frontmatter of `strategies/*.md`, picks ≤ 3 ranked slugs, runs each in the Docker sandbox, and validates via truth-diff (`core/validator.py`) or semantic judge (`core/semantic_judge.py`). Success bumps `confidence` and records the domain in `validated_on`; miss escalates to `StrongAgent` with `prior_attempts`.
- **Cache miss (`core/agent.py`, `core/agent_prompts.py`)** — `StrongAgent` runs a tool-calling loop: `fetch_url` → `grep_doc`/`view_doc` → `run_code` → `compare_to_truth` → `save_strategy` + `append_memory` → `finish`.

`--explore` adds a parallel discovery pair:
- **`core/explore_router.py`** — Tier 0 runs `strategies/<slug>.explore.py` with no LLM selection call; Tier 1 ranks alternates across all explore cards and sample-validates with the *current* extraction strategy.
- **`core/explorer.py` (`core/explorer_prompts.py`)** — `Explorer` discovers peer URLs and saves `<slug>.explore.{py,md}`. Discovered URLs are then batch-extracted with the winning extraction strategy (zero further LLM calls).

Supporting modules: `core/agent_utils.py` (shared agent-loop helpers), `core/docs.py` (doc store), `core/sandbox.py` (Docker wrapper + strategy contracts), `core/llm.py` (OpenRouter client, `CostTracker`, retry/error policy), `core/memory_manager.py`, `core/http.py`, `core/url_utils.py`, `core/iter_extend.py`, `core/log_setup.py`, `core/progress.py`, and `runner.py` (runs inside Docker).

### Invariants to Preserve

- **No bulky string reaches a model's context directly.** Large tool outputs go through `core.docs.handle_doc(bulk, meta, tool_name, run_dir, ns=...)`. `ns` is keyword-only with no default on purpose so agent and Explorer docs never mix.
- **Docs are addressed in chunks, never lines.** `view_doc` returns raw bytes with no markers or newline translation so selectors/regexes written by models match the real page verbatim.
- **`core/docs.py:doc_path` is the security boundary.** Models pass `(category, doc_id)`, never filesystem paths. Never join model-supplied strings onto paths directly.
- **Both agents finish by reference, not by value.** `finish()` accepts a `doc_id`/`category` and the harness reads the full payload back from disk.
- **Strategy contracts are enforced, not advised.** Canonical text lives in `STRATEGY_CONTRACT` and `EXPLORE_CONTRACT` in `core/sandbox.py` (interpolated into prompts) — edit them there. Strategy files must not execute anything at import time.
- **`fetch_url_summary` never truncates HTML and never decodes binary.** The binary check is a denylist so unknown or absent `Content-Type` headers still decode.
- **`ContextLimitError` subclasses `RuntimeError` deliberately** (`core/llm.py`) so both agent loops catch `RuntimeError` and persist `output.json` and `costs.json` cleanly.
- **Memory only expands the search space, never contracts it.** Do not store absence claims ("this site has no sitemap").
- **Agent and Explorer are not fully mirrored yet.** `Explorer` has `create_memory`, age-rendered memory reads, and `memory_writes.json`, while `StrongAgent` routes subagent results through the parent doc store. Verify capabilities in code before assuming symmetry.

### Testing & Repo Conventions

- Modules import constants via `from config import STRATEGIES_DIR` (module-local bindings). Use `tests/conftest.py`'s `tmp_strategies_dir` and `tmp_memory_dir` fixtures instead of monkeypatching `config.*` alone.
- Tests are named after the behavior or regression they pin (e.g., `test_grep_anchors.py`, `test_finish_by_docref.py`, `test_malformed_tool_args.py`). Add targeted regression tests in that style.
- `runs/` is gitignored and is the primary debugging surface (`agent_log.md`, `explore_log.md`, `docs/`, `code_iterations/`, `costs.json`).
- `strategies/` and `memory/` are checked-in strategy/memory artifacts. Hand-editing is fine (keep valid YAML frontmatter), but avoid stylistic churn on LLM-generated strategies.
- `Dockerfile` builds the sandbox image only; the host CLI never runs inside it. `.dockerignore` excludes `strategies/`, `memory/`, and `runs/` because strategies are mounted read-only per invocation.
