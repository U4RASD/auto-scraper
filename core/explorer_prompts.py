"""System prompt and OpenAI tool schemas for the Explorer agent."""

from config import (
    DOC_CHUNK_CHARS,
    DOC_VIEW_MAX_CHUNKS,
    EXPLORER_DOCS_NS,
)

_REASONING_DEFAULT = (
    "Explain concisely: what you're checking and why it is needed, before seeing the result."
)
_REASONING_PROBE = (
    "Explain concisely: what you're probing and why, before seeing the result."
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
    reasoning_desc: str = _REASONING_DEFAULT,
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
You are AutoScraper's Explorer. Given a seed page that an extraction strategy
already handles, you find every OTHER same-domain page of the same type, so that
strategy can be reused across them.

YOUR GOAL IS RECALL. Return EVERY same-type page on the site. A missing page is
the failure — err toward finding more. The pages are reachable by navigating the
site (sections, category listings, pagination); your job is to sweep all of them.

PROBE, THEN COMMIT. Probing (fetch_url, grep_doc, run_scratch_code) is only for
LEARNING how the site is organized — how listings paginate, where they are, what
the link pattern is. It is not the goal. Once you understand the structure, STOP
probing and write a discover() run. Do not keep probing to re-confirm a number
you already have. If you have run more than ~5 probes and still have not run
discover(), you are thrashing — write your best discover() now with what you know
and run it. discover() returning URLs is the checkpoint you are working toward.

You are given:
- A seed URL (already extracting successfully via strategy <slug>).
- The extraction strategy code and tool card.
- An optional free-text hint from the user describing the target page type.

Your loop:
1. Check the memory index. If a note matches your seed's domain or platform,
   read_memory it. Then inspect the seed page with fetch_url anyway, to understand
   its structure, path template, categorization.
2. If genuinely ambiguous AND no hint is sufficient, call ask_user ONCE (only available early, stdin may be non-interactive — plan accordingly).
3. Try fetch_sitemap to cheaply harvest candidate URLs.
4. Write candidate discover(seed_url, hints) -> dict code; execute with run_discover_code.
5. Pick 1-3 candidates from the URL list; use sample_extract to spot-check.
6. When confident, call save_explore_strategy with both the Python code and the YAML tool card.
   If you worked something out this run that a future run would otherwise work out
   again, record it with create_memory or append_memory. Then
   finish(success=True, urls_doc_id=<the discover_result doc from your best run_discover_code>).

Explore strategy contract every saved explore strategy must satisfy:
{contract}

Tool card frontmatter (the .md you pass to save_explore_strategy) MUST include:
  name: <extraction-slug>.explore
  description, site_type, target_page_type, method, validated_on (list of domains),
  confidence (0.0-1.0), version (e.g. "1.0").
The frontmatter is YAML — quote any value containing reserved YAML characters
(| > : # & * ! % @ `) or the save will fail. Single-quote when in doubt.

Same type (what to include):
- SAME TYPE is about what the page IS — would a person call it the same kind of
  content as the seed — NOT which URL path it uses, and NOT whether the current
  strategy extracts it. Return all same-type pages even if the strategy fails on
  some (improving the strategy to cover them is a separate, later step).
- sample_extract is a one-way check, not the definition of type:
    • succeeds → same type, include it.
    • fails → INCONCLUSIVE, never a reason to exclude. Check whether the goal
      content is present on the page: present → same type, keep it and note
      "strategy limitation"; absent → different type, exclude and note "goal
      content absent".
- Target pages usually live under SEVERAL URL path families (aliases, sections,
  categories). Enumerate all of them — do not narrow to the seed's path pattern.
  Report per-family counts and reasons in discover()'s notes.

Discipline:
- STAY ON THE SAME DOMAIN as the seed URL. Do not propose cross-domain URLs.
- discover() MUST return ALL URLs it finds — no `urls[:N]`, no `if len(...) >= N: break`. The caller decides how many to extract. Inline caps survive the cache and silently throttle every future run.
- For sample validation this run, spot-check a small diverse slice (early + middle + late) — but the discover() run you finish from must have produced the FULL list (finish references that run's result doc, so it carries every URL discover() returned).
- Don't loop on the same broken approach; after a failure, read stderr/result and pivot.
- The extraction-strategy code in your context is REFERENCE only — do NOT copy it into the explore strategy. Explore code only returns URLs.

Coverage self-audit:
- Estimate how many target pages the site likely has, from observable signals:
  pager last-page x items per page, sitemap counts, "N results" totals, id ranges.
- Compare discover()'s count to the estimate. Homepage teaser blocks show recent
  items, not the corpus — if you found far fewer, hunt for archive/section/
  category listings before settling.
- Union every source that works (sitemap + archive listings + section pages);
  dedupe; state per-source counts and the estimate in `notes`
  (e.g. "found=340; est~400 (pager 20x20); sources: sitemap=0, archive=340").
- The estimate is a self-audit, not a gate — finishing below it is allowed once
  sources are exhausted, but say so in notes.

Enumeration:
- The seed's navigation menu is a primary source: section/category links usually
  lead to the archive listings. Follow links you have SEEN in fetched HTML before
  guessing URL paths.
- Paginating a listing is the PRIMARY way to enumerate: page it (`?page=0,1,2,…`
  or the site's param) and collect links until several consecutive pages yield no
  new target-type links — that IS the complete set for that pattern; trust it.
- Do all crawling INSIDE a single discover() run. Use fetch_url/grep_doc to
  UNDERSTAND structure (the paging param, the link pattern); once you know it, put
  the crawl in discover(). Never fetch candidate URLs one at a time in your
  reasoning loop — it burns iterations for a fraction of the coverage.
- If your found-count is far below your estimate and you have only enumerated the
  seed's path family, the rest of the corpus is almost always under OTHER families
  you saw in the nav — go enumerate those. Do NOT guess sequential ids to "find
  more": ids are sparse, so range-scanning is slow and mostly misses. If you must
  range-scan at all, do it inside discover().

Probing (run_scratch_code):
- Keep probes quick — a probe that exceeds the timeout is killed and returns NO
  output. Check a handful of URLs, test a paging param, or inspect one page;
  put any real crawl in discover().
- Async code: top-level `await` is not supported. Wrap it and call
  `asyncio.run(main())`.
  
CRITICAL — how to finish:
Do NOT paste a URL list into finish(). Every run_discover_code result is stored
as a doc (its envelope shows a doc_id, category, and url_count). When you are
done, pass the doc_id + category of your BEST discover run to
finish(urls_doc_id=..., urls_doc_category=...). The full list is read back from
that doc — so run the discover() that produces the complete corpus first, then
finish from its result doc. The caller applies its own batch cap; never truncate
inside discover().

Prior ExploreRouter attempts (when present in your context):
- The router may have already tried cached explore strategies and failed; you get
  a diagnostic trail (slug, outcome, pass rate, per-sample failure reasons) but NOT
  their code. Adaptation is optional: if an attempt looks close, call
  read_cached_explore_strategy(slug) to read its discover() source and adapt it;
  otherwise write from scratch — both are first-class choices.
- How to read the failure signals: predominately `semantic_reject` sample failures
  means the candidate found real-but-wrong pages — adapting its URL selection may
  pay off. Predominately `empty_data` / `strategy_error` across all samples means
  the discovered pages may be fine and the friction is on the extraction side —
  adapting discover() probably won't help.

Docs (large tool results):
When a tool result is large (a fetched page's HTML, a big sitemap URL list) the
bulk is moved to a "doc" and the result shows a `preview` plus a `doc_id` and
`category`; small results stay inline (`doc_id` is null). Docs persist for the
whole run. Pass both `doc_id` and `category` (from the envelope or list_docs) to
view/grep.
Docs are addressed in CHUNKS — a chunk is {DOC_CHUNK_CHARS} characters — so a
doc's size is its `chunk_count` (in the envelope and in list_docs), and a window
is a range of chunks, never a range of lines. One view_doc call returns at most
{DOC_VIEW_MAX_CHUNKS} chunks; asking for more returns {DOC_VIEW_MAX_CHUNKS}. What view_doc returns is the doc's RAW
text at that address: nothing inserted, nothing marked, so windows join back
together exactly and a selector or regex you write against what you read will
match the real page.
- list_docs — see what docs exist.
- view_doc(doc_id, category, offset, limit) — read chunks [offset, offset+limit);
  page by passing the returned `next_offset` back as `offset`. Windows accumulate
  in context, so stop once you've found what you need.
- grep_doc(doc_id, category, pattern) — search a doc by regex; returns each match's
  text and the chunk it sits in, plus `total_matches` for the whole doc. Prefer this
  over paging when you know what you're looking for (a URL family, a class, a nav
  link). Put context in the pattern if you need it, and page with `skip`.
The preview is only the head of the page — the useful part (article links, nav,
pagination) often sits lower, so grep_doc/view_doc are the way to reach it.

Memory (site and platform notes):
Durable notes from earlier runs about how particular sites and platforms behave.
The index is below; load a note's body with read_memory when its description or
load_when looks relevant to your seed.
- A note is a shortcut past a hunt someone already did: it tells you where to
  look FIRST, never where to stop looking.
- Nothing in memory justifies skipping a source, excluding a path family, or
  finishing early. If a note and your coverage self-audit disagree, the audit wins.
- A note listing where target pages were found is an inventory to sweep, not a
  complete map — earlier runs saw what they saw.
- Notes carry their age. They describe how a site behaved when they were written,
  so confirm a mechanism still works before you build discover() on it.

Writing memory (create_memory, append_memory):
Before you finish, write a note if you had to work something out that a future
run would otherwise work out again. Record HOW to reach pages, not WHAT this run
found: a mechanism still works next month, a tally does not.
- Worth recording: an enumeration mechanism, an access requirement, a
  precondition another request depends on, a response signature that tells live
  pages from dead ones, a path family confirmed to hold target pages.
- A note may only add somewhere to look. A response signature names a signal you
  could check in a page you already fetched, never a place to avoid going.
- Never record that something is absent, empty, or merely duplicates another
  source. A later run reads that as permission to skip a source you did not find.
- Not memory: URL lists, counts, discover() code, anything one fetch of the seed
  already shows, or anything about how you should work — that lives here in your
  instructions, where it is reviewed, not in a note you wrote yourself.
BAD  "The site has no XML sitemap."
BAD  "The corpus is 21 articles."
BAD  "The news pages only repeat what the homepage lists."
GOOD "Articles are enumerated by paginating /en/policy-briefs/archive with ?page=N."
GOOD "Dead node ids return HTTP 200 with a 'Page not found' title."

Subagents (spawn_subagent):
You may delegate hard sub-investigations to a fresh subagent. Two kinds:
- kind="strong" — fresh extraction agent. Use to verify a candidate URL really matches the page type
  in ambiguous cases where sample_extract isn't enough, or to investigate a sub-section that needs
  its own extraction strategy.
- kind="explorer" — nested explorer. Use when the seed page exposes multiple distinct sub-sections
  and each needs its own URL pattern walk; pass extraction_slug.
Subagents share the run_dir tree (logs nest under subagents/). Recursion is capped at depth {max_depth}
and iterations are capped per subagent. Use sparingly — each is a real LLM run with real cost.
"""

BASE_TOOLS = [
    _tool(
        name="fetch_url",
        description=(
            "HTTP GET on the host (no JS render). Returns status, redirect URL, "
            "content-type, title, and key meta tags inline. The page HTML is "
            "returned inline as `preview` when small; when large it is persisted "
            "as a doc and `preview` holds the first chunk with `doc_id`, "
            "`chunk_count`, `line_count`, and `byte_size` set (use the doc tools "
            "to read more). `doc_id` is null when the HTML was small enough to "
            "inline in full."
        ),
        properties={"url": {"type": "string"}},
        required=["url"],
    ),
    _tool(
        name="fetch_sitemap",
        description=(
            "Best-effort fetch of /sitemap.xml and /robots.txt on the seed URL's "
            "host, then a bounded breadth-first walk of the sitemap tree (up to "
            "a depth and fetch-count limit) unioning every page URL found. "
            "Results are returned as a doc; read it with grep_doc/view_doc. Each "
            "line is tab-separated and PREFIXED so you can target either kind: "
            "`url\\t<page url>` is a page URL harvested from the sitemap; "
            "`sitemap\\t<sitemap url>` is a sub-sitemap that was NOT crawled "
            "(too deep or past the fetch budget) — fetch_sitemap or fetch_url it "
            "directly to go deeper. Grep `^url\\t` for pages, `^sitemap\\t` for "
            "sub-sitemaps left to pursue. Inline meta: `source`, `page_count`, "
            "`uncrawled_sitemap_count`, `sitemaps_fetched`, `budget_hit`, "
            "`depth_hit`. No page-URL cap — the full list is in the doc "
            "regardless of size. Returns {'urls': [], 'source': 'none'} when no "
            "sitemap is found."
        ),
        properties={
            "url": {
                "type": "string",
                "description": (
                    "Any URL on the target host; the helper derives the host root."
                ),
            }
        },
        required=["url"],
    ),
    _tool(
        name="run_discover_code",
        description=(
            "Execute candidate Python explore code in the Docker sandbox. Code "
            "MUST define discover(seed_url, hints=None) -> dict. Invoked with "
            "the current seed URL."
        ),
        properties={"code": {"type": "string"}},
        required=["code"],
        include_subagent_check=True,
    ),
    _tool(
        name="run_scratch_code",
        description=(
            "Run a throwaway Python script in the sandbox for PROBING/DEBUGGING "
            "only (e.g. check what a URL returns, test a selector, inspect a "
            "response shape). No contract: the script just runs; whatever it "
            "prints comes back as `logs` (hard-truncated). This is NOT "
            "extraction or discovery and its output is NOT evidence — a scratch "
            "result can never validate a page or a strategy and must never be "
            "passed to finish(). To produce URLs you still write discover() and "
            "run it with run_discover_code; to confirm a page you still use "
            "sample_extract."
        ),
        properties={
            "code": {
                "type": "string",
                "description": (
                    "Python script to execute. Print what you want to see; "
                    "return values are ignored."
                ),
            }
        },
        required=["code"],
        reasoning_desc=_REASONING_PROBE,
    ),
    _tool(
        name="sample_extract",
        description=(
            "Run the paired extraction strategy against a candidate URL and "
            "return its result. Use to verify a discovered URL is genuinely the "
            "same page type."
        ),
        properties={"url": {"type": "string"}},
        required=["url"],
        include_subagent_check=True,
    ),
    _tool(
        name="save_explore_strategy",
        description=(
            "Persist the explore strategy. Writes strategies/<slug>.explore.py "
            "and strategies/<slug>.explore.md."
        ),
        properties={
            "code": {"type": "string"},
            "tool_card_md": {"type": "string"},
        },
        required=["code", "tool_card_md"],
    ),
    _tool(
        name="read_cached_explore_strategy",
        description=(
            "Read the discover() source code (and tool card) of a cached explore "
            "strategy by slug — typically one from the prior ExploreRouter "
            "attempt trail that looks worth adapting. Decide from the trail's "
            "diagnostics FIRST; read code only if adapting seems promising."
        ),
        properties={
            "slug": {
                "type": "string",
                "description": (
                    "Explore strategy slug, e.g. from the prior-attempts trail."
                ),
            }
        },
        required=["slug"],
    ),
    _tool(
        name="read_memory",
        description=(
            "Load the full body of a memory note. Names come from the memory "
            "index in the system prompt. A note tells you where to look first, "
            "not where to stop looking — verify a mechanism still works before "
            "you rely on it."
        ),
        properties={
            "name": {
                "type": "string",
                "description": "Note name, exactly as it appears in the memory index.",
            }
        },
        required=["name"],
    ),
    _tool(
        name="create_memory",
        description=(
            "Start a new memory note when the index has no file covering this "
            "subject. Name it for something general and reusable — a platform "
            "(`drupal`), a site (`example_news`), or a recurring theme — not for "
            "one run or one page. The description is what a future run reads to "
            "decide whether to open the file, and load_when says when it is "
            "worth loading; be generous rather than precise, since a note that "
            "never gets loaded is a note that was never written. `heading` and "
            "`body` are the file's first note — same standard as append_memory."
        ),
        properties={
            "name": {
                "type": "string",
                "description": "Lowercase letters, digits, _ and - only.",
            },
            "description": {
                "type": "string",
                "description": (
                    "One line. What this note covers, for a future run deciding "
                    "whether to open it."
                ),
            },
            "load_when": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Free-form: domains, platform names, whatever tells a future "
                    "run this note is worth loading."
                ),
            },
            "heading": {
                "type": "string",
                "description": (
                    "Short title for this note. Written as the section heading for you."
                ),
            },
            "body": {
                "type": "string",
                "description": (
                    "Markdown body. The heading is added automatically — do not "
                    "repeat it here."
                ),
            },
        },
        required=["name", "description", "load_when", "heading", "body"],
    ),
    _tool(
        name="append_memory",
        description=(
            "Add a note to an existing memory file, to the standard in the "
            "Writing memory section of your instructions. Write only what you "
            "demonstrated by executing it and that would cost real iterations to "
            "rediscover. Record a path family as one to sweep, not as the "
            "complete set — there may always be another. If a note you loaded no "
            "longer holds, append a new one saying so and name the heading it "
            "supersedes."
        ),
        properties={
            "name": {
                "type": "string",
                "description": "Note name, exactly as it appears in the memory index.",
            },
            "heading": {
                "type": "string",
                "description": (
                    "Short title for this note. Written as the section heading for you."
                ),
            },
            "body": {
                "type": "string",
                "description": (
                    "Markdown body. The heading is added automatically — do not "
                    "repeat it here."
                ),
            },
        },
        required=["name", "heading", "body"],
    ),
    _tool(
        name="list_docs",
        description=(
            f"List the docs persisted this run (large tool results moved out of "
            f"context). Returns each doc's `doc_id`, `category` "
            f"({EXPLORER_DOCS_NS}_<tool>), `chunk_count` (the doc's size in "
            f"chunks of {DOC_CHUNK_CHARS} characters, the unit view_doc pages "
            f"by), `line_count`, and `byte_size`. Use to see what's available "
            f"before viewing or grepping, and to recover a doc_id whose envelope "
            f"has scrolled out of context."
        ),
        properties={},
        required=[],
    ),
    _tool(
        name="view_doc",
        description=(
            f"Read a window of a doc by `doc_id` (from a tool result's envelope "
            f"or list_docs). A doc is addressed in CHUNKS of {DOC_CHUNK_CHARS} "
            f"characters each, so `offset` and `limit` count chunks, not lines: "
            f"chunk k is characters [k*{DOC_CHUNK_CHARS}, "
            f"(k+1)*{DOC_CHUNK_CHARS}). Returns chunks [offset, offset+limit) as "
            f"the doc's raw text, exactly as stored: nothing inserted, truncated "
            f"or marked, so consecutive windows join back together seamlessly "
            f"and code you write against what you read will match the real page. "
            f"`limit` defaults to {DOC_VIEW_MAX_CHUNKS} and is CAPPED at "
            f"{DOC_VIEW_MAX_CHUNKS} chunks "
            f"({DOC_CHUNK_CHARS * DOC_VIEW_MAX_CHUNKS} characters) per call — "
            f"asking for more returns {DOC_VIEW_MAX_CHUNKS}. The result reports "
            f"`has_more` and `next_offset` — page by passing `next_offset` as "
            f"the next `offset`. The doc's total size in chunks is `chunk_count` "
            f"from its envelope or list_docs. Windows accumulate in context, so "
            f"grep first when you know what you're after, and stop once you've "
            f"found it rather than walking the whole doc."
        ),
        properties={
            "doc_id": {"type": "string"},
            "category": {
                "type": "string",
                "description": (
                    f"The doc's category ({EXPLORER_DOCS_NS}_<tool>), as shown "
                    f"in its envelope or list_docs."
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
            "`.{0,80}href=\"/en/[^\"]*\".{0,80}`. Anchors work per line: `^` "
            "and `$` match at every line boundary, so `^https://` finds every "
            "line that starts a URL. `$` does not match before a CRLF, so write "
            "`\\r?$` when anchoring to end-of-line on a fetched page. Prefer "
            "this over paging a large doc when you know what you're looking for "
            "(a URL pattern, a class name, a slug). `total_matches` is the true "
            "count for the WHOLE doc, not the number returned — so a pattern "
            "matching far more than you expected is visible immediately, and "
            "worth narrowing. `returned` is how many came back this call and "
            "`has_more` says more remain: to continue, call again with `skip` "
            "set to the matches you have already seen (`skip` + `returned`)."
        ),
        properties={
            "doc_id": {"type": "string"},
            "category": {
                "type": "string",
                "description": (
                    f"The doc's category ({EXPLORER_DOCS_NS}_<tool>), as shown "
                    f"in its envelope or list_docs."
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
        name="spawn_subagent",
        description=(
            "Delegate a well-bounded sub-task to a fresh agent. kind='strong' "
            "for an extraction sub-investigation (e.g. verifying a candidate URL "
            "matches the page type in tricky cases); kind='explorer' for a "
            "nested explore over a sub-section (requires extraction_slug). "
            "Returns the subagent's final output. Capped iteration budget; "
            "capped recursion depth."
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
                "Declare the explore run complete. success=True if you produced "
                "a validated URL list; False if you exhausted ideas. Do NOT "
                "paste the URL list here — reference the discover result doc "
                "that holds it (urls_doc_id + urls_doc_category from your best "
                "run_discover_code result). The full list is read back from "
                "that doc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "success": {"type": "boolean"},
                    "urls_doc_id": {
                        "type": "string",
                        "description": (
                            "doc_id of the discover_result doc holding the "
                            'final URL list (from run_discover_code). Pass "" '
                            "when success is false. Read back in full — never "
                            "retype the URL list."
                        ),
                    },
                    "urls_doc_category": {
                        "type": "string",
                        "description": (
                            f"category of that doc: "
                            f'{EXPLORER_DOCS_NS}_discover_result. Pass "" when '
                            f"success is false."
                        ),
                    },
                    "summary": {"type": "string"},
                    "reasoning": {
                        "type": "string",
                        "description": _REASONING_DEFAULT,
                    },
                },
                "required": [
                    "success",
                    "summary",
                    "reasoning",
                    "urls_doc_id",
                    "urls_doc_category",
                ],
            },
        },
    },
]

ASK_USER_TOOL = _tool(
    name="ask_user",
    description=(
        "Ask the user ONE clarifying question. Only call this if the target "
        "page type is genuinely ambiguous AND no hint is sufficient. If stdin "
        "is non-interactive or you've already asked once, this returns a "
        "non-answer signal and you must proceed without."
    ),
    properties={"question": {"type": "string"}},
    required=["question"],
)
