# AutoScraper Architecture

This document describes how AutoScraper is structured, how data flows between routers, agents, the doc store, and the Docker sandbox, and which invariants must hold when modifying the codebase.

---

## High-Level Flow

```mermaid
flowchart TD
    CLI["main.py CLI\n(URL + --goal + optional flags)"] --> HasCache{"Cached strategies exist\nand not --no-router / --fresh?"}

    HasCache -- Yes --> Router["Router (core/router.py)\nModerate LLM reads YAML frontmatter only\nPicks <= 3 slugs -> sandbox -> validate"]
    HasCache -- No --> Agent

    Router -- Hit --> SeedOK["Seed extraction succeeded\n(winning_slug + data)"]
    Router -- Miss (with prior_attempts) --> Agent["StrongAgent (core/agent.py)\nfetch_url -> grep/view_doc -> run_code\n-> validate -> save_strategy -> finish"]

    Agent -- Success --> SeedOK
    Agent -- Failure --> ExitOut["Persist output.json\nPrint JSON to stdout\nPrint cost summary to stderr"]

    SeedOK --> Mode{"Execution mode"}
    Mode -- Single page --> ExitOut
    Mode -- "--urls-file" --> Batch["Zero-LLM batch replay\nrun_strategy() per URL"] --> ExitOut
    Mode -- "--explore" --> ExpRouter{"Explore cache enabled?\n(not --no-explore-router / --fresh)"}

    ExpRouter -- Yes --> ER["ExploreRouter (core/explore_router.py)\nTier 0: exact slug (no LLM)\nTier 1: moderate LLM picks alternates\nSample-validates with current extraction slug"]
    ExpRouter -- No --> Explorer

    ER -- Hit --> BatchDisc["Batch-extract discovered URLs\n(capped by --explore-max if set)"] --> ExitOut
    ER -- Miss (with attempts trail) --> Explorer["Explorer (core/explorer.py)\nfetch_url / fetch_sitemap / run_scratch_code\n-> run_discover_code -> sample_extract\n-> save_explore_strategy -> finish"]

    Explorer -- Success --> BatchDisc
    Explorer -- Failure --> ExitOut
```

---

## Core Modules

| Module | Role |
| --- | --- |
| [`main.py`](../main.py) | Click CLI entrypoint. Orchestrates extraction (`Router` → `StrongAgent`), `--explore` (`ExploreRouter` → `Explorer`), `--urls-file` batch replay, JSON output persistence, and cost reporting. |
| [`config.py`](../config.py) | Single source of truth for models (`STRONG_MODEL`, `MODERATE_MODEL`), paths, iteration limits, sandbox timeouts, doc-store thresholds, and memory staleness settings. |
| [`core/router.py`](../core/router.py) | Cache-hit dispatcher for extraction. Reads only YAML frontmatter from `strategies/*.md`, picks ≤ 3 candidates, runs each in the sandbox, validates via truth-diff or semantic judge, updates `confidence` and `validated_on`. |
| [`core/agent.py`](../core/agent.py) | `StrongAgent` tool-calling loop for learning or repairing extraction strategies. Writes per-run artifacts under `runs/<ts>_<host>/`. |
| [`core/agent_prompts.py`](../core/agent_prompts.py) | System prompt and tool schemas for `StrongAgent`. |
| [`core/explore_router.py`](../core/explore_router.py) | Two-tier cache dispatcher for `--explore`. Tier 0 tries exact-slug `<slug>.explore.py` with zero LLM selection cost; Tier 1 ranks alternates across all explore cards and sample-validates with the current extraction strategy. |
| [`core/explorer.py`](../core/explorer.py) | `Explorer` tool-calling loop for discovering same-domain, same-page-type peer URLs and saving `<slug>.explore.{py,md}`. |
| [`core/explorer_prompts.py`](../core/explorer_prompts.py) | System prompt and tool schemas for `Explorer`. |
| [`core/agent_utils.py`](../core/agent_utils.py) | Shared pure helpers used by both agent loops (`strip_reasoning_fields`, `parse_tool_arguments`, `extract_reasoning_fields`, `format_tool_call_summary`). |
| [`core/docs.py`](../core/docs.py) | Doc store funnel (`handle_doc`) and chunk-addressed read tools (`list_docs`, `view_doc`, `grep_doc`, `read_doc_lines`). |
| [`core/sandbox.py`](../core/sandbox.py) | Docker invocation wrapper (`run_strategy`, `run_code`, `run_explore_strategy`, `run_discover_code`, `run_scratch_code`) plus canonical `STRATEGY_CONTRACT` and `EXPLORE_CONTRACT` strings. |
| [`runner.py`](../runner.py) | Executed **inside** the Docker container. Imports the mounted strategy file and runs `run()`, `discover()`, or top-level script code, capturing strategy stdout to stderr and emitting one JSON result line to real stdout. |
| [`core/llm.py`](../core/llm.py) | OpenRouter OpenAI-compatible client, `CostTracker`, recursive subagent cost rollup (`aggregate_cost`), retry backoff, and `ContextLimitError` / `RuntimeError` boundary. |
| [`core/http.py`](../core/http.py) | `fetch_url_summary`: plain HTTP GET with binary-type denylist, decode-size ceiling, and zero HTML truncation. |
| [`core/memory_manager.py`](../core/memory_manager.py) | Persistence and frontmatter management for `memory/agent/`, `memory/explorer/`, and `strategies/`. |
| [`core/validator.py`](../core/validator.py) | `has_meaningful_data` (recursive leaf emptiness check) and `compare_to_truth` (normalized field-by-field truth comparison). |
| [`core/semantic_judge.py`](../core/semantic_judge.py) | Moderate-LLM sanity check used by `Router` and `ExploreRouter` when no `--truth` fixture is provided. |
| [`core/url_utils.py`](../core/url_utils.py) | Pure `filter_explore_urls` filter (invalid, off-domain, seed-URL, and deduplication stats). |
| [`core/iter_extend.py`](../core/iter_extend.py) | Interactive TTY prompt to extend `max_iterations` for top-level runs (auto-skipped on non-TTY stdin and subagents). |
| [`core/log_setup.py`](../core/log_setup.py) | Configures root stderr logging (`--verbose` / `--silent`), keeping `stdout` strictly JSON. |
| [`core/progress.py`](../core/progress.py) | String truncation helper for log lines. |

---

## Context Management: The Doc Store

Large tool outputs (fetched HTML, sitemaps, `run_code` data, `discover()` URL lists, subagent results) never enter the LLM context unbounded. Every bulky tool splits its output into `meta` (small inline fields) and `bulk` (serialized text) and passes them through `core.docs.handle_doc(...)`:

```mermaid
flowchart LR
    Tool["Agent Tool\n(fetch_url, fetch_sitemap,\nrun_code, run_discover_code)"] --> Funnel["handle_doc(bulk, meta, tool, run_dir, ns=...)"]
    Funnel -- "len(bulk) <= DOC_SIZE_THRESHOLD_CHARS\nand not force" --> Inline["Inline envelope\ndoc_id: null\npreview: full bulk"]
    Funnel -- "Over threshold or force=True" --> Persist["Write raw UTF-8 verbatim to\n<run_dir>/docs/<ns>_<tool>/<doc_id>.txt"]
    Persist --> Ref["Envelope with preview\n+ doc_id + category + chunk_count"]
    Ref --> Read["Model reads on demand:\ngrep_doc -> view_doc(offset, limit)\nfinish(doc_id, category)"]
```

### Key Doc-Store Properties

- **Chunk addressing, not line addressing:** Chunk `k` is characters `[k * DOC_CHUNK_CHARS, (k + 1) * DOC_CHUNK_CHARS)`. Minified HTML is often one line, so line-based windows cannot bound context size.
- **Byte-for-byte fidelity:** `_read_raw` and `_write_raw` disable newline translation (`newline=""`), and `view_doc` inserts no markers or truncation notices. Consecutive windows stitch back cleanly so regexes/selectors written by the model match the real page.
- **Namespace isolation:** `ns` (`agent_docs` vs `explorer_docs`) is keyword-only with no default. Two agents sharing a `run_dir` cannot see each other's docs via `list_docs`.
- **Security boundary:** Models pass `(category, doc_id)`, never paths. `core.docs.doc_path` validates both segments against `^[a-z0-9_]+\Z` before joining to `<run_dir>/docs/`.
- **Finish by reference:** Both `StrongAgent` and `Explorer` pass a `doc_id` to `finish(...)`, and the harness loads the full JSON/URL payload back from disk instead of asking the LLM to retype large payloads.

---

## Sandbox Execution Boundary

```mermaid
flowchart LR
    Host["Host process (core/sandbox.py)"] -- "Mounts strategy dir :ro\nPasses mode, url, goal, hints" --> Docker["Docker container\n(autoscraper-sandbox:latest)"]
    Docker --> Runner["runner.py\nRedirects sys.stdout -> sys.stderr\nImports strategy & calls run()/discover()"]
    Runner -- "Strategy print() logs -> stderr" --> Host
    Runner -- "Single JSON outcome line -> real stdout" --> Host
```

- Every sandbox run uses a unique container name (`autoscraper_<hex>`). On `subprocess.TimeoutExpired`, `_force_remove_container` runs `docker rm -f` so containers never leak.
- `_parse_runner_output` scans stdout from the end for the last JSON object so stray native writes to fd 1 cannot break parsing.
- Strategy files must not execute code at import time; `runner.py` imports the module before invoking `run()` or `discover()`.

---

## Key Invariants

1. **Contract strings live in `core/sandbox.py`:** `STRATEGY_CONTRACT` and `EXPLORE_CONTRACT` are interpolated into the system prompts at runtime. Edit them in `core/sandbox.py`, not in the prompt modules.
2. **`fetch_url_summary` never truncates HTML and never decodes known binary types:** Binary detection is a denylist so unknown or missing `Content-Type` headers still decode. Responses over `_MAX_DECODE_BYTES` are refused rather than silently truncated.
3. **`ContextLimitError` subclasses `RuntimeError`:** Both agent loops catch `RuntimeError` around `chat()` to persist `output.json` and `costs.json` cleanly before exiting. Non-retryable `APIStatusError` codes (e.g., `401`, `402`, `404`) are likewise wrapped into `RuntimeError`, while transient statuses (`408`, `425`, `429`, `5xx`) retry with exponential backoff.
4. **Memory only expands the search space:** Notes record verified mechanics, access patterns, and trap signatures — never absence claims ("this site has no sitemap") that can silently shrink future runs when stale.
5. **Module-local config bindings in tests:** Modules use `from config import STRATEGIES_DIR` etc. Tests must use the `tmp_strategies_dir` / `tmp_memory_dir` fixtures in `tests/conftest.py` so every importer's binding is patched consistently.
