# AutoScraper

An adaptive, agentic web scraper that **learns** how to scrape sites, **caches** working scrapers as reusable Python strategies, and **accumulates** cross-site notes in long-term memory.

Each strategy is a small Python module built for one site type and goal, written by an LLM inside a Docker sandbox, validated against ground truth or a semantic check, and reused by a cheap router on future runs.

> Status: **open-source proof of concept.** Single-machine, file-backed CLI, ready to run directly or from inside a coding agent (Claude Code, Codex, Cursor, OpenCode, Antigravity).

## How it works

On a cache miss, a **strong agent** fetches the page, searches large responses through an on-disk doc store, writes and tests Python in a Docker sandbox, and saves the working code to `strategies/` plus reusable notes to `memory/`. On later runs, a **moderate router** reads only the YAML frontmatter of saved strategies, runs the top candidates, and escalates back to the strong agent only if they fail. **Expensive to learn, nearly free to reuse.**

| Role | Example model | Responsibility |
| --- | --- | --- |
| **Strong agent** | `moonshotai/kimi-k2.7-code` | Cache miss: inspects the page, iterates on Python in Docker, validates, and saves the strategy and memory notes. |
| **Moderate router** | `google/gemini-2.5-flash-lite` | Cache hit: reads strategy frontmatter, picks ranked candidates, runs and validates them, and escalates with the attempt trail on failure. |

Both call OpenRouter (OpenAI-compatible API), so you can configure `STRONG_MODEL` and `MODERATE_MODEL` independently in `config.py`.

## Quickstart

Requirements: macOS, Linux, or Windows, Docker, [`uv`](https://docs.astral.sh/uv/), and an [OpenRouter](https://openrouter.ai) API key.

```bash
# 1. Create the Python environment (Python 3.10+; 3.13 recommended)
uv venv --python 3.13
uv pip install -r requirements.txt

# 2. Configure your OpenRouter key
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-...

# 3. Build the sandbox image (one-time; installs Playwright + Chromium)
docker build -t autoscraper-sandbox:latest .

# 4. Run on a target URL
uv run python main.py "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html" \
    --goal "extract the book's title, price, and availability text"
```

Stdout is strictly a single JSON payload; progress logs and cost totals go to stderr. Rebuild the Docker image whenever `Dockerfile` or `runner.py` changes.

## Usage

Every command takes a positional URL and a required `--goal`:

```bash
# Single page (uses cached strategy if one matches, otherwise learns one)
uv run python main.py "<url>" --goal "<what to extract>"

# Strict field-by-field validation against a ground-truth JSON file
uv run python main.py "<url>" --goal "<...>" --truth fixtures/books_toscrape_smoke.json

# Batch-extract many URLs with the winning strategy (zero extra LLM calls)
uv run python main.py "<seed-url>" --goal "<...>" --urls-file urls.txt

# Discover peer pages on the same domain and batch-extract them
uv run python main.py "<seed-url>" --goal "<...>" \
    --explore "other product pages on this site" --explore-max 5

# Skip the cache and force the strong agent to re-learn from scratch
uv run python main.py "<url>" --goal "<...>" --no-router
```

### Flags

| Flag | Purpose |
| --- | --- |
| `--goal TEXT` | What to extract or find (required). |
| `--truth PATH` | Expected JSON output for strict field-by-field validation on the positional URL. |
| `--hints TEXT` | Optional free-text hints passed to both router and agent. |
| `--no-router` | Skip cached extraction strategies and go straight to the strong agent. |
| `--urls-file PATH` | File with one URL per line to batch-run with the winning strategy. |
| `--explore [TEXT]` | Discover same-domain pages of the same type and extract them. Mutually exclusive with `--urls-file`. |
| `--explore-max N` | Cap how many discovered URLs are batch-extracted (default: no cap). |
| `--no-explore-router` | Skip cached explore strategies and go straight to the Explorer agent. |
| `--no-reasoning` | Omit `reasoning` and `subagent_considered` tool fields to save tokens. |
| `--verbose` / `--silent` | Show debug reasoning or suppress non-error logs. |
| `--fresh` | Isolated debug run: neither reads nor updates persistent `strategies/` or `memory/`. |

## Run inside a coding agent

AutoScraper is built to be driven by coding agents such as **Claude Code**, **OpenAI Codex**, **Cursor**, **OpenCode**, and **Antigravity**:

- **Built-in instructions and skill:** [`AGENTS.md`](AGENTS.md) (imported by [`CLAUDE.md`](CLAUDE.md)) and the portable Agent Skill at [`.agents/skills/autoscraper/SKILL.md`](.agents/skills/autoscraper/SKILL.md) give agents the exact CLI flags, exit codes, and debugging workflow.
- **Clean stdout/stderr split:** `stdout` is pure JSON; logs and costs go to `stderr`.
- **Non-interactive safe:** interactive prompts (`ask_user`, iteration extension, batch escalation) are skipped automatically when stdin is not a TTY.

See [`docs/coding-agents.md`](docs/coding-agents.md) for per-agent setup, exit-code handling, and copy-paste recipes.

## Learned files and contracts

All learned state is stored as plain files in the repository:

- **`strategies/`**: each extraction strategy is a pair of `<slug>.py` and `<slug>.md` (YAML frontmatter + notes). Explore strategies live beside them as `<slug>.explore.{py,md}`.
- **`memory/`**: durable site and platform notes split into `memory/agent/` and `memory/explorer/`.
- **`runs/<UTC-timestamp>_<host>/`**: per-run `output.json`, `costs.json`, `agent_log.md`, `explore_log.md`, `code_iterations/`, and `docs/` (verbatim persisted bulky tool outputs).

### Strategy contracts

Every extraction strategy in `strategies/` exposes:

```python
def run(url: str, goal: str, hints: dict | None = None) -> dict:
    # Returns {"status": "ok", "data": {...}} or {"status": "error", "reason": "..."}
```

Every explore strategy exposes:

```python
def discover(seed_url: str, hints: dict | None = None) -> dict:
    # Returns {"status": "ok", "urls": [...], "notes": "..."} or {"status": "error", "reason": "..."}
```

Both execute inside `autoscraper-sandbox:latest` (Python 3.13 with `httpx`, `requests`, `beautifulsoup4`, `lxml`, `parsel`, `selectolax`, and Playwright Chromium).

### Run a saved strategy with zero LLM calls

```bash
uv run python -c '
import json
from core.sandbox import run_strategy
print(json.dumps(run_strategy(
    "books_toscrape_product",
    "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html",
    "extract the book title, price, and availability",
), indent=2))
'
```

## Configuration and testing

Edit [`config.py`](config.py) to swap models (`STRONG_MODEL`, `MODERATE_MODEL`), adjust iteration limits (`MAX_AGENT_ITERATIONS`, `MAX_EXPLORER_ITERATIONS`), sandbox timeouts (`SANDBOX_TIMEOUT_SECONDS`), or doc-store chunking thresholds.

Run the test suite (mocks Docker and OpenRouter):

```bash
uv run pytest -q
```

## Further reading

- [`docs/architecture.md`](docs/architecture.md): flow diagrams, module map, doc store design, sandbox boundary, and invariants.
- [`docs/coding-agents.md`](docs/coding-agents.md): running AutoScraper inside coding agents, exit codes, and debugging workflows.
