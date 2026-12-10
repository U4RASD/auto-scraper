"""Runtime configuration for AutoScraper.

All model slugs, directory paths, sandbox settings, iteration limits,
doc-store dimensions, and memory policies live here. Comments document why
each value is set the way it is.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Models & OpenRouter API
# ---------------------------------------------------------------------------

STRONG_MODEL = "moonshotai/kimi-k2.7-code"
MODERATE_MODEL = "moonshotai/kimi-k2.7-code"

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Transient upstream LLM failures (provider errors, rate limits, 5xx, dropped
# connections) are retried with exponential backoff before giving up, so a
# single blip doesn't kill a long, expensive agent run.
LLM_MAX_RETRIES = 3
LLM_RETRY_BACKOFF_BASE = 2.0  # seconds; delay = base * 2**attempt

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent
STRATEGIES_DIR = PROJECT_ROOT / "strategies"
MEMORY_DIR = PROJECT_ROOT / "memory"

# Memory notes are namespaced per agent, mirroring the doc store's
# explorer_docs / agent_docs split: each agent reads and writes only its own
# namespace. Directories are created at point of use (memory_manager), the
# same way RUNS_DIR is created inside _new_run_dir rather than here.
AGENT_MEMORY_DIR = MEMORY_DIR / "agent"
EXPLORER_MEMORY_DIR = MEMORY_DIR / "explorer"
RUNS_DIR = PROJECT_ROOT / "runs"

# ---------------------------------------------------------------------------
# Sandbox & execution limits
# ---------------------------------------------------------------------------

SANDBOX_IMAGE = "autoscraper-sandbox:latest"
SANDBOX_TIMEOUT_SECONDS = 120

# run_scratch_code: contract-free script execution for probing/debugging. Its
# stdout is hard-truncated before returning so a runaway print can't blow the
# context budget, and it runs under its own (typically shorter) wall-clock cap.
SCRATCH_OUTPUT_CHAR_LIMIT = 4_000
SCRATCH_TIMEOUT_SECONDS = 60

MAX_AGENT_ITERATIONS = 20
MAX_EXPLORER_ITERATIONS = 40
EXPLORE_SAMPLE_SIZE = 2
MAX_EXPLORE_CANDIDATES = 2

MAX_SUBAGENT_DEPTH = 2
MAX_SUBAGENT_STRONG_ITERATIONS = 8
MAX_SUBAGENT_EXPLORER_ITERATIONS = 12

# When a top-level run hits its iteration cap on an interactive TTY, the user is
# offered the chance to grant more iterations in batches of this size.
EXTEND_ITERATIONS_BATCH = 5

# How many times finish() may be bounced back for a missing/unresolvable
# result reference before the run is downgraded and ended. Small: this is a
# self-correction budget, not a retry loop.
MAX_FINISH_RETRIES = 2

# ---------------------------------------------------------------------------
# Doc store
# ---------------------------------------------------------------------------

# Large tool results (e.g. fetched HTML) over the threshold are persisted under
# <run_dir>/<DOCS_DIRNAME>/ and replaced inline by a preview. Threshold and
# preview are in characters; kept modest so a single fetched page can't blow
# the context budget while the preview still shows the page head.
DOCS_DIRNAME = "docs"

# Each agent writes into its own NAMESPACE below that one root: a doc's category
# is "<ns>_<tool_name>", so the namespace is a folder level and StrongAgent and
# the Explorer keep separate doc trees even when they share a run dir (which they
# do in the --explore flow). list_docs filters by namespace, so neither agent
# sees the other's docs. Namespaces must never be prefixes of one another.
EXPLORER_DOCS_NS = "explorer_docs"
AGENT_DOCS_NS = "agent_docs"

# Shared by both namespaces: a doc is a doc whichever agent wrote it, and chunk
# addressing MUST stay global — an envelope's chunk_count is only meaningful if
# view_doc pages by the same unit.
DOC_SIZE_THRESHOLD_CHARS = 6_000
DOC_PREVIEW_CHARS = 2_000

# Doc read tools (view_doc / grep_doc) address a doc by CHUNK, not by line: a
# chunk is a fixed span of characters, so chunk k is characters [k*W, (k+1)*W).
# Line offsets can't bound a doc with no line structure — a minified page is one
# line, so a line window is the whole document — whereas a chunk window is
# bounded by construction and every part of a doc stays reachable. Chunks are an
# ADDRESS only: view_doc returns the raw characters at that address, unmodified,
# so consecutive windows stitch back together exactly.
DOC_CHUNK_CHARS = 2_000      # characters per chunk — the unit of address
DOC_VIEW_MAX_CHUNKS = 4      # chunks per view_doc window (so 8,000 chars max)
DOC_GREP_MAX_MATCHES = 100   # matches per grep_doc call; not model-settable

# discover() results and code are stored as docs. The result doc holds the URL
# list (one per line); the model sees a preview of this many lines plus the
# doc_id + count, and finish() reads the FULL list back from the result doc.
DISCOVER_RESULT_PREVIEW_LINES = 30

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

# read_memory annotates every note with its age. Past this many days the
# rendered note also carries a point-in-time caveat. Suppressed below the
# threshold on purpose: a caveat on every read is boilerplate the model
# learns to skip, so its presence has to mean something. Sites drift on a
# monthly scale, not a daily one.
MEMORY_STALE_AFTER_DAYS = 30

# A note's description is the one part of memory that reaches EVERY future run:
# it is rendered into the system prompt index whether or not the note is opened.
# The model writes it after reading pages we do not control, so it is the one
# field where a single run can impose a cost on every run after it. Capped at a
# length a real one-line summary fits inside — long enough that a good
# description survives untouched, short enough that a bad one cannot dominate
# the prompt. Applied on read as well as on write, so a hand-edited or
# pre-existing note is covered too.
MEMORY_DESCRIPTION_MAX_CHARS = 200
