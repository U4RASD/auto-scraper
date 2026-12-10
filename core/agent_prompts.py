"""System prompt and OpenAI tool schemas for StrongAgent."""

from config import (
    AGENT_DOCS_NS,
    DOC_CHUNK_CHARS,
    DOC_PREVIEW_CHARS,
    DOC_VIEW_MAX_CHUNKS,
)

_REASONING_CONCISE = (
    "Explain concisely: what you're checking and why it is needed, before seeing the result."
)
_REASONING_ONE_SENTENCE = (
    "One sentence: what you're checking and why it is needed, before seeing the result."
)
_SUBAGENT_CONSIDERED_DESC = (
    "REQUIRED. Answer these three questions before running inline:\n"
    "1. Iteration count and failed attempts so far: state the numbers.\n"
    "2. Is this attempt testing a different approach than the last failure, or a minor tweak?\n"
    "3. Given (1) and (2): why inline rather than spawn_subagent?\n"
    "If you are past attempt 2 and switching to a substantially different approach, "
    "you should be spawning a subagent, not answering this field."
)


def _tool(
    name: str,
    description: str,
    properties: dict[str, dict],
    required: list[str],
    *,
    reasoning_desc: str = _REASONING_ONE_SENTENCE,
    include_subagent_check: bool = False,
) -> dict:
    """Build an OpenAI function-tool definition with standard reasoning fields."""
    props = dict(properties)
    props["reasoning"] = {"type": "string", "description": reasoning_desc}
    req = [*required, "reasoning"]
    if include_subagent_check:
        props["subagent_considered"] = {
            "type": "string",
            "description": _SUBAGENT_CONSIDERED_DESC,
        }
        req.append("subagent_considered")
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": req,
            },
        },
    }


SYSTEM_PROMPT = """\
You are AutoScraper's strong agent. You build reusable web scraping strategies for one URL + goal at a time.

Your loop:
1. Read any relevant memory and existing strategies for context (lazy-loaded).
2. Explore the page with fetch_url to understand structure (HTML, meta, JS-rendering hints). A large page comes back as a doc — see Docs below.
3. Write candidate Python extraction code and execute it via run_code in a Docker sandbox.
4. If the user provided expected truth, validate with compare_to_truth — pass the attempt's doc_id/category, not the data — and read the diff to iterate.
5. When the extraction satisfies the goal, save the strategy with save_strategy (for reuse) and append cross-site lessons to memory with append_memory.
6. Call finish() to complete.

Strategy contract every saved strategy must satisfy:
{contract}

Tool card frontmatter (the .md you pass to save_strategy) MUST include:
  name, description, site_type, goal, inputs, outputs,
  validated_on (list of domains), confidence (0.0-1.0), version (e.g. "1.0").
The frontmatter is YAML — quote any value containing reserved YAML chars
(| > : # & * ! % @ `) or the save will fail. When in doubt, single-quote
the value.

Iteration discipline:
- Don't loop on the same approach. After a failure, look at the diff or stderr — what specifically went wrong? Adjust hypothesis, then code.
- Read failures.md before designing. It lists approaches that consistently fail — don't reinvent them.
- Strategy slugs are descriptive AND reusable: "shopify_product", "wp_article", "static_html_blog". They name a site type + goal, NOT a specific domain.
- Cross-site lessons (anti-bot patterns, JS-render quirks, header tricks) belong in memory. Site-specific selectors belong in the strategy code.
- Be terse in your reasoning text — the user reads tool calls, not commentary.
{hypothesis_rule}
CRITICAL — finishing with a result:
Every run_code call stores that attempt's extraction — the `data` object your
strategy returned, and only that — as a doc, and hands you back its `doc_id`
and `category`. An attempt that extracted nothing still gets a doc: it holds
`{{}}` and the result says `data_present: false`. To finish, point at the
attempt whose result the user should receive:

    finish(success=True, data_doc_id="<id>", data_doc_category="<category>", ...)

That doc IS the output. It is read back in full, so a 50,000-character article
body reaches the user exactly as the strategy returned it. Never retype,
summarize or truncate an extraction into finish — there is nothing to copy, and
a result you retype is a result you get wrong.
The attempt you point at must have returned status "ok" with a non-empty
"data". Finishing with success=True on an attempt whose "data" is empty or
missing is recorded as a failure, because that is what the caller does with it.
An attempt whose doc holds `{{}}` resolves to no data, so it can never be a
successful finish however it is labelled.

Docs (large tool results):
A fetched page is usually far too big to sit in your context. When it is, the
HTML is moved to a "doc": the result keeps the small fields inline (status,
title, meta) and adds `preview` plus a `doc_id` and `category` you use to read
the rest. A small page stays inline in full and `doc_id` is null.
Docs are addressed in CHUNKS — a chunk is {chunk_chars} characters — so a doc's
size is its `chunk_count` (in the result and in list_docs), and a window is a
range of chunks, never a range of lines. A minified page is ONE line, so lines
cannot address it; chunks always can. One view_doc call returns at most
{view_max_chunks} chunks; asking for more returns {view_max_chunks}.
- list_docs — what docs exist this run, with each one's chunk_count. Use it to
  recover a doc_id whose result has scrolled out of context.
- view_doc(doc_id, category, offset, limit) — read chunks [offset, offset+limit);
  page by passing the returned `next_offset` back as `offset`.
- grep_doc(doc_id, category, pattern) — regex search; returns each match's text
  and the chunk it sits in, plus `total_matches` for the whole doc. Page with
  `skip`. Only the match comes back, so put context in the pattern itself:
  `.{{0,80}}<h1[^>]*>.{{0,120}}`.

How to work a page you are writing an extractor for:
- GREP FIRST. The preview is the first {preview_chars} characters, which on a
  real page is almost all <head> — meta tags, scripts, stylesheets. What you need
  (the headline, the article body, the JSON-LD block, the container class) sits
  further down. Searching for it costs one call; paging to it costs many.
- Then make a bounded view_doc call around the chunk grep reported, to see the
  markup around your target before you write a selector.
- What view_doc returns is the doc's RAW text at that address — nothing inserted,
  truncated or marked. A selector or regex you write against what you read will
  match the real page. That is the point of reading this way rather than guessing.
- Every window you read stays in your context for the rest of the run. Stop once
  you have what you need; do not walk a doc end to end.
- If a doc is nothing but binary noise (a PDF or image fetched as text), do not
  page through it. Note it and get the content another way.

Subagents (spawn_subagent):
You can delegate well-bounded sub-investigations to a subagent. Use this when
a sub-task is genuinely separable and benefits from a fresh context window —
e.g. figuring out a detail page's auth flow before extracting, verifying a
candidate URL really matches the page type, or, once you've saved a strategy,
spawning an `explorer` subagent to find peer URLs.
- kind="strong" → fresh StrongAgent (its own goal/url, no truth, can save_strategy and append_memory).
- kind="explorer" → fresh Explorer for an already-saved strategy slug; pass `extraction_slug`.
A subagent's result comes back as a doc, like every other large tool result: a
preview plus `doc_id` and `category`, with `data_keys` (kind="strong") or
`url_count` (kind="explorer") so you know its scale before reading. Read it with
grep_doc/view_doc.
A kind="strong" result is an extraction like your own, stored in YOUR doc store,
so you may finish on it directly when the child did the work you were asked for —
no need to re-run it yourself. Prefer your own run_code attempt when you have an
equivalent one: it is the attempt your saved strategy reproduces.
A kind="explorer" result is a URL list, not an extraction. It is context to grep,
never the run's output.
Subagents share the parent run_dir tree (logs and their own docs nest under
subagents/), but their working docs stay theirs — only the result reaches you.
Their own iteration cap is smaller. Recursion is capped at depth {max_depth}.
Use sparingly — each subagent is a real LLM run with real cost.
"""

TOOLS_SCHEMA = [
    _tool(
        name="read_memory",
        description=(
            "Load the full body of a named memory file. Names come from the "
            "memory index in the system prompt."
        ),
        properties={"name": {"type": "string"}},
        required=["name"],
        reasoning_desc=_REASONING_CONCISE,
    ),
    _tool(
        name="read_strategy",
        description=(
            "Load an existing strategy's code and tool card by slug. Useful "
            "when an existing strategy might be adaptable."
        ),
        properties={"slug": {"type": "string"}},
        required=["slug"],
    ),
    _tool(
        name="fetch_url",
        description=(
            f"HTTP GET on the host (no JS render). Returns status, final URL, "
            f"content-type, <title> and key meta tags inline. The page HTML is "
            f"returned inline as `preview` when the page is small, and `doc_id` "
            f"is null. When it is large the HTML is persisted as a doc instead: "
            f"`preview` holds only the first {DOC_PREVIEW_CHARS} characters "
            f"(on a real page, mostly <head>) and `doc_id`, `category`, "
            f"`chunk_count`, `line_count` and `byte_size` are set — read the "
            f"rest with grep_doc/view_doc rather than re-fetching. Use to "
            f"explore page structure."
        ),
        properties={"url": {"type": "string"}},
        required=["url"],
    ),
    _tool(
        name="list_docs",
        description=(
            f"List the docs persisted this run (large tool results moved out of "
            f"context). Returns each doc's `doc_id`, `category` "
            f"({AGENT_DOCS_NS}_<tool>), `chunk_count` (the doc's size in chunks "
            f"of {DOC_CHUNK_CHARS} characters, the unit view_doc pages by), "
            f"`line_count`, and `byte_size`. Use to see what's available before "
            f"viewing or grepping, and to recover a doc_id whose result has "
            f"scrolled out of context."
        ),
        properties={},
        required=[],
    ),
    _tool(
        name="view_doc",
        description=(
            f"Read a window of a doc by `doc_id` (from a tool result or "
            f"list_docs). A doc is addressed in CHUNKS of {DOC_CHUNK_CHARS} "
            f"characters each, so `offset` and `limit` count chunks, not lines: "
            f"chunk k is characters [k*{DOC_CHUNK_CHARS}, "
            f"(k+1)*{DOC_CHUNK_CHARS}). Returns chunks [offset, offset+limit) "
            f"as the doc's raw text, exactly as stored: nothing inserted, "
            f"truncated or marked, so consecutive windows join back together "
            f"seamlessly and a selector you write against what you read will "
            f"match the real page. `limit` defaults to {DOC_VIEW_MAX_CHUNKS} "
            f"and is CAPPED at {DOC_VIEW_MAX_CHUNKS} chunks "
            f"({DOC_CHUNK_CHARS * DOC_VIEW_MAX_CHUNKS} characters) per call — "
            f"asking for more returns {DOC_VIEW_MAX_CHUNKS}. The result reports "
            f"`has_more` and `next_offset` — page by passing `next_offset` as "
            f"the next `offset`. The doc's total size in chunks is "
            f"`chunk_count` from its result or list_docs. Windows accumulate in "
            f"context, so grep first when you know what you're after, and stop "
            f"once you've found it rather than walking the whole doc."
        ),
        properties={
            "doc_id": {"type": "string"},
            "category": {
                "type": "string",
                "description": (
                    f"The doc's category ({AGENT_DOCS_NS}_<tool>), as shown in "
                    f"its result or list_docs."
                ),
            },
            "offset": {
                "type": "integer",
                "description": "0-based first CHUNK to return. Default 0.",
            },
            "limit": {
                "type": "integer",
                "description": (
                    f"Max chunks to return. Optional; defaults to and is capped "
                    f"at {DOC_VIEW_MAX_CHUNKS}."
                ),
            },
        },
        required=["doc_id", "category"],
    ),
    _tool(
        name="grep_doc",
        description=(
            "Search one doc (by `doc_id`) with a regex `pattern`. Each match "
            "comes back as the TEXT the pattern matched plus `chunk`, the chunk "
            "number it starts in — pass it straight to view_doc as `offset` to "
            "read around the hit. A match that crosses a chunk boundary also "
            "carries `spans_to` (the last chunk it reaches), so pass `limit` "
            "wide enough to cover both. Only the matched text is returned, so "
            "if you want surrounding context, put it in the pattern: "
            "`.{0,80}<h1[^>]*>.{0,120}`. Anchors work per line: `^` and `$` "
            "match at every line boundary, so `^https://` finds every line that "
            "starts a URL. `$` does not match before a CRLF, so write `\\r?$` "
            "when anchoring to end-of-line on a fetched page. This is the first "
            "thing to reach for on a fetched page: the preview is mostly "
            "<head>, and the markup you are writing a selector against "
            "(headline, article body, JSON-LD, container class) is further "
            "down. `total_matches` is the true count for the WHOLE doc, not the "
            "number returned — so a pattern matching far more than you expected "
            "is visible immediately, and worth narrowing. `returned` is how "
            "many came back this call and `has_more` says more remain: to "
            "continue, call again with `skip` set to the matches you have "
            "already seen (`skip` + `returned`)."
        ),
        properties={
            "doc_id": {"type": "string"},
            "category": {
                "type": "string",
                "description": (
                    f"The doc's category ({AGENT_DOCS_NS}_<tool>), as shown in "
                    f"its result or list_docs."
                ),
            },
            "pattern": {
                "type": "string",
                "description": (
                    "Regex pattern (Python re syntax). Matched as a regex "
                    "against the doc text; never executed."
                ),
            },
            "skip": {
                "type": "integer",
                "description": (
                    "Number of matches to skip before returning any. Pass the "
                    "previous call's `skip` + `returned` to continue past what "
                    "you've seen. Optional (default 0)."
                ),
            },
        },
        required=["doc_id", "category", "pattern"],
    ),
    _tool(
        name="run_code",
        description=(
            "Execute candidate Python code in the Docker sandbox. The code MUST "
            "define run(url, goal, hints=None) -> dict. Will be invoked with "
            "the current run's url/goal/hints. The attempt's extraction — the "
            "`data` object alone, never the status envelope — is stored as a "
            "doc; an attempt that extracted nothing gets a doc holding `{}`. "
            "The result gives you the verdict inline (sandbox status, strategy "
            "status/reason, which keys `data` holds, whether it is empty, "
            "stderr logs) plus `doc_id` and `category` for the extraction. Read "
            "it with view_doc/grep_doc if you need to inspect it, and pass the "
            "same doc_id/category to finish() to hand it back as the run's "
            "output."
        ),
        properties={"code": {"type": "string"}},
        required=["code"],
        include_subagent_check=True,
    ),
    _tool(
        name="compare_to_truth",
        description=(
            "Diff a run_code attempt's extraction against the user-provided "
            "truth. Only available when truth was supplied. Point at the "
            "attempt by doc_id/category from its run_code result — the data is "
            "read back from the doc, so never retype an extraction here. "
            "Returns matches, missing, wrong fields."
        ),
        properties={
            "data_doc_id": {
                "type": "string",
                "description": (
                    "doc_id of the run_code result to check, from that "
                    "attempt's result."
                ),
            },
            "data_doc_category": {
                "type": "string",
                "description": (
                    f"category of that doc ({AGENT_DOCS_NS}_run_code), as "
                    f"shown in the run_code result."
                ),
            },
        },
        required=["data_doc_id", "data_doc_category"],
    ),
    _tool(
        name="save_strategy",
        description=(
            "Persist a working strategy. Writes strategies/<slug>.py and "
            "strategies/<slug>.md."
        ),
        properties={
            "slug": {"type": "string"},
            "code": {"type": "string"},
            "tool_card_md": {"type": "string"},
        },
        required=["slug", "code", "tool_card_md"],
    ),
    _tool(
        name="append_memory",
        description=(
            "Append a cross-site lesson to a memory file. Heading is a short "
            "title; body is the lesson."
        ),
        properties={
            "name": {"type": "string"},
            "heading": {"type": "string"},
            "body": {"type": "string"},
        },
        required=["name", "heading", "body"],
    ),
    _tool(
        name="spawn_subagent",
        description=(
            "Delegate a well-bounded sub-task to a fresh agent. kind='strong' "
            "for a sub-investigation; kind='explorer' to find peer URLs for an "
            "already-saved extraction strategy (requires extraction_slug). "
            "Returns the outcome inline — success, summary, the slug it saved, "
            "and `data_keys` (strong) or `url_count` (explorer) — plus a "
            "preview and `doc_id`/`category` for the result itself. Read the "
            "result with grep_doc/view_doc. A kind='strong' result is an "
            "extraction in your own doc store and may be passed to finish() "
            "directly if the child did the work you were asked for; a "
            "kind='explorer' result is a URL list and cannot be — it is context "
            "to grep. Capped iteration budget; capped recursion depth."
        ),
        properties={
            "kind": {"type": "string", "enum": ["strong", "explorer"]},
            "goal": {
                "type": "string",
                "description": (
                    "Sub-task description (for kind=strong) or hint about "
                    "target page type (for kind=explorer)."
                ),
            },
            "url": {
                "type": "string",
                "description": "URL the subagent works on (seed URL for explorer).",
            },
            "hints": {
                "type": "string",
                "description": "Optional free-text hints to pass to the subagent.",
            },
            "extraction_slug": {
                "type": "string",
                "description": (
                    "Required when kind=explorer: the saved strategy slug to "
                    "find peers for."
                ),
            },
        },
        required=["kind", "goal", "url"],
    ),
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Declare the run complete. success=True if the extraction met "
                "the goal; False if you exhausted ideas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "success": {"type": "boolean"},
                    "data_doc_id": {
                        "type": "string",
                        "description": (
                            "doc_id of the run_code attempt whose extraction is "
                            'this run\'s output. Pass "" when success is false. '
                            "Read back in full — never retype the extraction."
                        ),
                    },
                    "data_doc_category": {
                        "type": "string",
                        "description": (
                            f"category of that doc: {AGENT_DOCS_NS}_run_code "
                            f"for your own attempt, or "
                            f"{AGENT_DOCS_NS}_spawn_subagent_strong for a "
                            f'strong subagent\'s extraction. Pass "" when '
                            f"success is false."
                        ),
                    },
                    "summary": {"type": "string"},
                    "reasoning": {
                        "type": "string",
                        "description": _REASONING_ONE_SENTENCE,
                    },
                },
                "required": [
                    "success",
                    "summary",
                    "reasoning",
                    "data_doc_id",
                    "data_doc_category",
                ],
            },
        },
    },
]
