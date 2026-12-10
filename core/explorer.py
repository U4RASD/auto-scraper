"""Explorer agent.

Strong-LLM loop that discovers same-domain, same-page-type URLs given a
seed URL and an existing extraction strategy. Uses OpenRouter via
tool-calling. On success, persists a reusable explore strategy keyed to
the extraction slug.
"""

import json
import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from config import (
    DISCOVER_RESULT_PREVIEW_LINES,
    DOC_CHUNK_CHARS,
    DOC_VIEW_MAX_CHUNKS,
    EXPLORER_DOCS_NS,
    EXPLORER_MEMORY_DIR,
    MAX_EXPLORER_ITERATIONS,
    MAX_FINISH_RETRIES,
    MAX_SUBAGENT_DEPTH,
    MAX_SUBAGENT_EXPLORER_ITERATIONS,
    MAX_SUBAGENT_STRONG_ITERATIONS,
    MEMORY_DIR,
    SCRATCH_OUTPUT_CHAR_LIMIT,
    SCRATCH_TIMEOUT_SECONDS,
    STRONG_MODEL,
)
from core import docs as docs_store
from core import memory_manager, progress, validator
from core.agent_utils import (
    extract_reasoning_fields,
    format_tool_call_summary,
    parse_tool_arguments,
    strip_reasoning_fields,
)
from core.docs import handle_doc
from core.explorer_prompts import (
    ASK_USER_TOOL as _ASK_USER_TOOL,
    BASE_TOOLS as _BASE_TOOLS,
    SYSTEM_PROMPT as _SYSTEM_PROMPT,
)
from core.http import fetch_url_summary
from core.iter_extend import prompt_extend_iterations
from core.llm import CostTracker, aggregate_cost, chat, make_client
from core.sandbox import (
    EXPLORE_CONTRACT,
    run_code,
    run_discover_code,
    run_scratch_code,
    run_strategy,
)
from core.url_utils import filter_explore_urls

_ASK_USER_MAX_ITERATIONS = 2
_ASK_USER_MAX_INVOCATIONS = 1

# JSON punctuation in a doc reference means the model serialized other
# arguments into it, rather than simply getting the id's shape wrong.
_SERIALIZED_ARGS_RE = re.compile(r"""["':{},]""")

_SITEMAP_UA = "Mozilla/5.0 (compatible; AutoScraper/0.1)"
_SITEMAP_MAX_FETCHES = 50    # max sub-sitemap HTTP fetches per fetch_sitemap call
_SITEMAP_MAX_DEPTH = 2       # how many levels of sitemap-index to descend into


class Explorer:
    """Autonomous URL-discovery agent for finding peer pages of a seed URL."""

    def __init__(
        self,
        seed_url: str,
        slug: str,
        goal: str,
        hint: str | None,
        extraction_strategy: dict,
        run_dir: Path,
        depth: int = 0,
        max_iterations: int | None = None,
        no_reasoning: bool = False,
        fresh: bool = False,
        prior_explore_attempts: list[dict] | None = None,
    ):
        """
        `extraction_strategy` = {"py": "...", "md": "..."} — the strategy the Explorer
        is finding peer pages for. Read-only context.
        `prior_explore_attempts` — the failed ExploreRouter attempt trail (if the
        router ran and missed), rendered as diagnostics into the initial context.
        Mirrors StrongAgent's `prior_attempts`.
        `run_dir` is the parent run directory (shared with the extraction agent when
        both ran in this invocation). Explorer writes explore_log.md and its docs
        (discover code/results, fetched pages, scratch) under it.
        `depth` and `max_iterations` are for subagent recursion bookkeeping.
        """
        self.seed_url = seed_url
        self.slug = slug
        self.goal = goal
        self.hint = hint
        self.no_reasoning = no_reasoning
        self.fresh = fresh
        self.prior_explore_attempts = prior_explore_attempts or []
        self.extraction_strategy = extraction_strategy
        self.run_dir = run_dir
        # This agent's doc namespace: its docs live under <run_dir>/docs/
        # explorer_docs_<tool>/, separate from anything StrongAgent writes into
        # the same run dir, and list_docs shows it only its own.
        self.docs_ns = EXPLORER_DOCS_NS
        self.depth = depth
        self.max_iterations = max_iterations or MAX_EXPLORER_ITERATIONS
        (self.run_dir / "scratch").mkdir(parents=True, exist_ok=True)
        self.attempt_n = 0
        self.scratch_n = 0
        self.ask_user_invocations = 0
        self.finish_retries = 0
        self.last_saved = False
        self.client = make_client()
        self.cost = CostTracker()
        self._log_lines: list[str] = []
        self.subagent_runs: list[dict] = []
        self._last_assistant_text: str = ""
        self.logger = logging.getLogger(self.log_name)

    # ------------------------------------------------------------------
    # Logging & prompt construction
    # ------------------------------------------------------------------

    @property
    def log_name(self) -> str:
        """Returns 'explorer' for the main loop, or 'subexplorer_lvl1', etc."""
        return "explorer" if self.depth == 0 else f"subexplorer_lvl{self.depth}"

    def _info(self, msg: str) -> None:
        self.logger.info("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _debug(self, msg: str) -> None:
        self.logger.debug("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _warning(self, msg: str) -> None:
        self.logger.warning("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _log(self, section: str, body: str) -> None:
        self._log_lines.append(f"\n## {section}\n\n{body}\n")
        (self.run_dir / "explore_log.md").write_text(
            "".join(self._log_lines), encoding="utf-8"
        )

    def _handle_malformed_tool_args(self, tc, raw: str, exc: Exception) -> dict:
        """Build a tool-message dict for a tool call whose JSON args failed to parse.

        Logs the failure (both progress + explore_log) and returns the dict that
        the caller should append to `messages` so the model can self-correct on
        the next iteration.
        """
        body = {
            "error": "Could not parse tool arguments as JSON",
            "raw_arguments": raw[:1500],
            "exception": str(exc),
        }
        self._log(
            f"Malformed tool args: {tc.function.name}",
            json.dumps(body, ensure_ascii=False, indent=2),
        )
        self._warning(
            f"malformed JSON args from {tc.function.name}: {progress.truncate(str(exc), 120)}"
        )
        return {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps(body),
        }

    def _build_messages(self) -> list[dict]:
        system = _SYSTEM_PROMPT.format(
            contract=EXPLORE_CONTRACT,
            max_depth=MAX_SUBAGENT_DEPTH,
            DOC_CHUNK_CHARS=DOC_CHUNK_CHARS,
            DOC_VIEW_MAX_CHUNKS=DOC_VIEW_MAX_CHUNKS,
        )
        # Index only: one line per note, bodies stay on disk until read_memory
        # asks for one, so an unread note costs a line rather than a page.
        memory_index = (
            [] if self.fresh else memory_manager.list_memories(EXPLORER_MEMORY_DIR)
        )
        system += "\n\nMemory index (load body with read_memory):\n"
        if memory_index:
            for m in memory_index:
                system += (
                    f"- {m['name']}: {m['description']} "
                    f"(load_when: {m.get('load_when') or []})\n"
                )
        else:
            system += "(no memory notes yet)\n"

        user_lines = [
            f"Seed URL: {self.seed_url}",
            f"Extraction strategy slug: {self.slug}",
            f"Extraction goal: {self.goal}",
            f"Hint: {self.hint or '(none — best-guess the target page type)'}",
            "",
            "Extraction tool card (READ-ONLY reference):",
            "```",
            self.extraction_strategy.get("md") or "(missing)",
            "```",
            "",
            "Extraction code (READ-ONLY reference — do NOT copy into your explore code):",
            "```python",
            self.extraction_strategy.get("py") or "(missing)",
            "```",
        ]
        if self.prior_explore_attempts:
            user_lines += [
                "",
                "ExploreRouter escalated to you after these cached-strategy attempts "
                "(diagnostics only — read code lazily with read_cached_explore_strategy "
                "if, and only if, an attempt looks worth adapting):",
                self._render_prior_attempts(),
            ]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(user_lines)},
        ]

    def _render_prior_attempts(self) -> str:
        """Compact structured rendering of the ExploreRouter attempt trail:
        slug, outcome, pass rate, filter stats, per-sample failure reasons.
        Deliberately excludes strategy code — the model fetches that on demand
        via read_cached_explore_strategy, protecting the context budget and
        avoiding anchoring on flawed code.
        """
        lines = []
        for a in self.prior_explore_attempts:
            fs = a.get("filter_stats") or {}
            fs_txt = f" filter={fs.get('input')}→{fs.get('output')}" if fs else ""
            lines.append(
                f"- slug={a.get('slug')} outcome={a.get('outcome')} "
                f"speculative={a.get('speculative')} pass_rate={a.get('pass_rate')} "
                f"reason={a.get('reason')}{fs_txt} urls_found={len(a.get('urls') or [])}"
            )
            for s in a.get("sample_results") or []:
                if not s.get("passed"):
                    lines.append(f"    · sample failed {s.get('url')}: {s.get('reason')}")
        return "\n".join(lines) or "(empty trail)"

    def _build_tools_schema(self, schema: list) -> list:
        if not self.no_reasoning:
            return schema
        return strip_reasoning_fields(schema)

    def _tools_schema(self, iteration: int) -> list[dict]:
        """ask_user is exposed only in the first _ASK_USER_MAX_ITERATIONS iterations."""
        if (
            iteration <= _ASK_USER_MAX_ITERATIONS
            and self.ask_user_invocations < _ASK_USER_MAX_INVOCATIONS
        ):
            return self._build_tools_schema(_BASE_TOOLS + [_ASK_USER_TOOL])
        return self._build_tools_schema(_BASE_TOOLS)

    # ------------------------------------------------------------------
    # Tool handlers
    # ------------------------------------------------------------------

    def _tool_fetch_url(self, url: str) -> dict:
        summary = fetch_url_summary(url)
        if "error" in summary:
            return summary
        # Split the summary: the HTML body is the bulk (funnelled to the doc
        # store when large); everything else stays inline as meta.
        html = summary.pop("html", "") or ""
        return handle_doc(html, summary, "fetch_url", self.run_dir, ns=self.docs_ns)

    def _fetch_one_sitemap(self, sm_url: str) -> tuple[list[str], list[str]]:
        """Fetch one sitemap and split its <loc> entries into (page_urls,
        child_sitemap_urls). A <loc> under a <sitemap> element is a child
        sitemap (sitemap-index); a <loc> under <url> is a page.
        """
        try:
            resp = httpx.get(
                sm_url,
                follow_redirects=True,
                timeout=15,
                headers={"User-Agent": _SITEMAP_UA},
            )
        except httpx.HTTPError:
            return [], []
        if resp.status_code != 200 or not resp.text.strip():
            return [], []
        soup = BeautifulSoup(resp.text, "xml")
        pages: list[str] = []
        children: list[str] = []
        for loc in soup.find_all("loc"):
            text = loc.get_text(strip=True)
            if not text:
                continue
            parent = loc.find_parent()
            parent_name = (parent.name or "").lower() if parent is not None else ""
            if parent_name == "sitemap":
                children.append(text)
            else:
                pages.append(text)
        return pages, children

    def _tool_fetch_sitemap(self, url: str) -> dict:
        """Try /sitemap.xml and /robots.txt on the host root, then walk the
        sitemap tree breadth-first, unioning every page URL it finds.

        Descent is bounded, not silent: it descends up to ``_SITEMAP_MAX_DEPTH``
        levels of sitemap-index and fetches at most ``_SITEMAP_MAX_FETCHES``
        sub-sitemaps in total. Any sub-sitemap left unfetched — because it sat
        beyond the depth limit or the fetch budget — is NOT dropped: its URL is
        written into the doc so the model can fetch it directly and go deeper.

        The doc is a prefixed, tab-separated list so grep_doc can target either
        kind of line:
            url\\t<page url>          — a page URL harvested from the sitemap
            sitemap\\t<sitemap url>   — a sub-sitemap left uncrawled; fetch it
        Grep ``^sitemap\\t`` to find sub-sitemaps to pursue, ``^url\\t`` for
        pages. No page-URL cap: the full list lives in the doc regardless of
        size; the model reads it with grep_doc/view_doc.
        """
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return {"urls": [], "source": "none", "error": "bad_url"}
        root = f"{parsed.scheme}://{parsed.netloc}"

        sitemap_candidates: list[str] = [f"{root}/sitemap.xml"]
        try:
            robots = httpx.get(
                f"{root}/robots.txt",
                follow_redirects=True,
                timeout=10,
                headers={"User-Agent": _SITEMAP_UA},
            )
            if robots.status_code == 200:
                for line in robots.text.splitlines():
                    m = re.match(r"(?i)\s*Sitemap:\s*(\S+)", line)
                    if m:
                        sitemap_candidates.insert(0, m.group(1))
        except httpx.HTTPError:
            pass

        for sm in sitemap_candidates:
            pages, seed_children = self._fetch_one_sitemap(sm)
            if not pages and not seed_children:
                continue  # not a usable sitemap; try the next candidate

            # Breadth-first walk of the sitemap-index tree. `fetches` counts the
            # ONE fetch already spent on `sm`. Every sub-sitemap we do not fetch
            # (depth limit or budget exhausted) is recorded in `uncrawled`.
            all_pages: list[str] = list(pages)
            uncrawled: list[str] = []
            seen_sitemaps: set[str] = {sm}
            fetches = 1
            budget_hit = False
            depth_hit = False

            # queue of (sitemap_url, depth); seed children are at depth 1
            queue: list[tuple[str, int]] = [(c, 1) for c in seed_children]
            while queue:
                child, depth = queue.pop(0)
                if child in seen_sitemaps:
                    continue
                seen_sitemaps.add(child)
                if depth > _SITEMAP_MAX_DEPTH:
                    depth_hit = True
                    uncrawled.append(child)      # too deep — hand it back
                    continue
                if fetches >= _SITEMAP_MAX_FETCHES:
                    budget_hit = True
                    uncrawled.append(child)      # out of budget — hand it back
                    continue
                child_pages, grandchildren = self._fetch_one_sitemap(child)
                fetches += 1
                all_pages.extend(child_pages)
                for gc in grandchildren:
                    queue.append((gc, depth + 1))

            # Dedupe while preserving order.
            seen_urls: set[str] = set()
            deduped: list[str] = []
            for u in all_pages:
                if u not in seen_urls:
                    seen_urls.add(u)
                    deduped.append(u)

            lines = [f"url\t{u}" for u in deduped] + [f"sitemap\t{s}" for s in uncrawled]
            bulk = "\n".join(lines)
            meta = {
                "source": sm,
                "page_count": len(deduped),
                "uncrawled_sitemap_count": len(uncrawled),
                "sitemaps_fetched": fetches,
                "budget_hit": budget_hit,
                "depth_hit": depth_hit,
            }
            return handle_doc(bulk, meta, "fetch_sitemap", self.run_dir, ns=self.docs_ns)
        return {"urls": [], "source": "none"}

    def _tool_run_discover_code(self, code: str) -> dict:
        self.attempt_n += 1
        # The sandbox writes the code to its own temp dir (auto-deleted after the
        # run) to execute it; we do not persist a copy under the run dir. Instead
        # the code and the result URL list are stored as docs, so the model can
        # re-inspect either with view_doc/grep_doc and finish() can read the full
        # list back by doc_id.
        result = run_discover_code(
            code=code,
            seed_url=self.seed_url,
            hints={"text": self.hint} if self.hint else None,
        )

        # Store the submitted code as a doc (for re-inspection across attempts).
        code_env = handle_doc(
            code,
            {"attempt": self.attempt_n},
            "discover_code",
            self.run_dir,
            ns=self.docs_ns,
            force=True,
        )

        # Pull the URL list out of the nested discover result; store it as a doc
        # (one URL per line) and hand the model a preview + doc_id + count rather
        # than the full list inline.
        inner = result.get("result") if isinstance(result, dict) else None
        inner = inner if isinstance(inner, dict) else {}
        urls = inner.get("urls")
        urls = urls if isinstance(urls, list) else []
        result_env = handle_doc(
            "\n".join(str(u) for u in urls),
            {
                "status": result.get("status"),
                "discover_status": inner.get("status"),
                "reason": inner.get("reason"),
                "notes": inner.get("notes"),
                "url_count": len(urls),
                "code_doc_id": code_env.get("doc_id"),
                "code_category": code_env.get("category"),
            },
            "discover_result",
            self.run_dir,
            ns=self.docs_ns,
            force=True,
        )
        # Trim the URL preview to a small number of lines regardless of size.
        preview_lines = (result_env.get("preview") or "").splitlines()
        result_env["preview"] = "\n".join(preview_lines[:DISCOVER_RESULT_PREVIEW_LINES])
        # Surface sandbox logs/exit for debugging failed runs.
        logs = result.get("logs")
        result_env["logs"] = logs if len(logs) <= 2000 else "…\n" + logs[-2000:]
        result_env["exit_code"] = result.get("exit_code")
        return result_env

    def _tool_run_scratch_code(self, code: str) -> dict:
        """Probe-only script execution. The full result is saved to disk; the
        model gets truncated logs plus a note that this is not validation.
        """
        self.scratch_n += 1
        result = run_scratch_code(code=code, timeout=SCRATCH_TIMEOUT_SECONDS)
        (self.run_dir / "scratch" / f"scratch_{self.scratch_n}.json").write_text(
            json.dumps(result, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )
        logs = result.get("logs") or ""
        truncated = len(logs) > SCRATCH_OUTPUT_CHAR_LIMIT
        out = {
            "status": result.get("status"),
            "logs": logs[:SCRATCH_OUTPUT_CHAR_LIMIT],
            "logs_truncated": truncated,
            "logs_empty": not logs.strip(),
            "exit_code": result.get("exit_code"),
            "note": (
                "scratch output is for probing only — it is not validation "
                "and cannot be passed to finish()."
            ),
        }
        # Surface the runner's error payload. Without it an exception is
        # indistinguishable from a script that simply printed nothing.
        for k in ("type", "message", "traceback", "timeout_seconds"):
            if result.get(k):
                out[k] = result[k]
        if out["logs_empty"] and out["status"] == "ok":
            out["hint"] = (
                "The script ran to completion and printed nothing. This is a real "
                "result, not a tool failure — your selectors or filters matched "
                "nothing. Bracket future probes with sentinel prints to confirm reach."
            )
        if result.get("status") == "timeout":
            out["hint"] = (
                f"Killed at the {result.get('timeout_seconds')}s limit with no output. "
                "Probes must be quick — don't scan id ranges or crawl many pages here. "
                "Check a few URLs or one page; put any real crawl in discover()."
            )
        return out

    def _tool_sample_extract(self, url: str) -> dict:
        hints = {"text": self.hint} if self.hint else None
        if self.fresh:
            code = (self.extraction_strategy or {}).get("py")
            if not code:
                return {
                    "status": "not_found",
                    "slug": self.slug,
                    "note": "fresh mode — no in-memory strategy code for this run",
                }
            return run_code(code, url, self.goal, hints)
        return run_strategy(self.slug, url, self.goal, hints=hints)

    def _tool_ask_user(self, question: str) -> dict:
        if not sys.stdin.isatty():
            return {"answered": False, "reason": "non_interactive"}
        if self.ask_user_invocations >= _ASK_USER_MAX_INVOCATIONS:
            return {"answered": False, "reason": "already_asked"}
        self.ask_user_invocations += 1
        sys.stderr.write(f"\n[Explorer question] {question}\n> ")
        sys.stderr.flush()
        try:
            answer = sys.stdin.readline().strip()
        except Exception as e:
            return {"answered": False, "reason": f"read_error: {e}"}
        return {"answered": True, "answer": answer}

    def _tool_read_memory(self, name: str) -> dict:
        if self.fresh:
            return {"name": name, "body": None, "note": "fresh mode — memory not available"}
        body = memory_manager.read_memory(name, EXPLORER_MEMORY_DIR)
        # Ages are rendered here rather than inside read_memory so the
        # extraction agent's read path stays untouched.
        return {"name": name, "body": memory_manager.render_memory_for_model(body)}

    def _memory_write_blocked(self) -> dict | None:
        """Writes are off in fresh mode, and off for subagents: a nested
        explorer sees one slice of the site and is the weakest position to
        write a durable note from. Reads stay on for both.
        """
        if self.fresh:
            return {"saved": None, "note": "fresh mode — memory not persisted"}
        if self.depth > 0:
            return {"saved": None, "note": "subagents do not write memory notes"}
        return None

    def _record_memory_write(self, op: str, path: Path, written: str) -> None:
        """Append {ts, op, file} to <run_dir>/memory_writes.json so a run can
        be joined to the notes it produced. Debug metadata, not something the
        model reads. `written` is the stamp the note itself carries, passed
        through from the write rather than re-read from the clock, so the two
        can actually be joined. Path is relative to MEMORY_DIR so entries stay
        unambiguous across agents. Best-effort: a failure here must not fail
        the write itself.
        """
        try:
            log = self.run_dir / "memory_writes.json"
            entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
        except Exception:
            entries = []
        try:
            rel = path.relative_to(MEMORY_DIR).as_posix()
        except ValueError:
            rel = str(path)
        entries.append({
            "ts": written,
            "op": op,
            "file": rel,
        })
        try:
            log.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        except Exception as e:
            self._debug(f"  memory_writes.json not updated: {type(e).__name__}: {e}")

    def _tool_create_memory(
        self,
        name: str,
        description: str,
        load_when: list,
        heading: str,
        body: str,
    ) -> dict:
        blocked = self._memory_write_blocked()
        if blocked:
            return blocked
        write = memory_manager.create_memory(
            name, description, load_when, heading, body, EXPLORER_MEMORY_DIR
        )
        self._record_memory_write("create", write.path, write.written)
        return {"saved": name, "created": True}

    def _tool_append_memory(self, name: str, heading: str, body: str) -> dict:
        blocked = self._memory_write_blocked()
        if blocked:
            return blocked
        write = memory_manager.append_memory(
            name, heading, body, EXPLORER_MEMORY_DIR, auto_create=False
        )
        self._record_memory_write("append", write.path, write.written)
        return {"saved": name, "created": False}

    def _tool_list_docs(self) -> dict:
        return {"docs": docs_store.list_docs(self.run_dir, ns=self.docs_ns)}

    def _tool_view_doc(
        self, doc_id: str, category: str, offset: int = 0, limit: int | None = None
    ) -> dict:
        return docs_store.view_doc(
            self.run_dir, category, doc_id, offset=offset, limit=limit
        )

    def _tool_grep_doc(
        self, doc_id: str, category: str, pattern: str, skip: int = 0
    ) -> dict:
        return docs_store.grep_doc(
            self.run_dir, category, doc_id, pattern, skip=skip
        )

    def _tool_save_explore_strategy(self, code: str, tool_card_md: str) -> dict:
        if self.fresh:
            return {"saved": None, "note": "fresh mode — strategy not persisted"}
        path = memory_manager.save_explore_strategy(self.slug, code, tool_card_md)
        self.last_saved = True
        return {"saved": str(path)}

    def _tool_read_cached_explore_strategy(self, slug: str) -> dict:
        if self.fresh:
            return {
                "slug": slug,
                "py": None,
                "md": None,
                "error": "fresh mode — cached explore strategies are not available",
            }
        try:
            slug = memory_manager._safe_slug(slug)
            found = memory_manager.read_explore_strategy(slug)
        except Exception as e:
            return {
                "slug": slug,
                "error": f"could not read explore strategy {slug!r}: {type(e).__name__}: {e}",
            }
        if not found.get("py"):
            return {"slug": slug, "error": f"no cached explore strategy named {slug!r}"}
        return {"slug": slug, "py": found.get("py"), "md": found.get("md")}

    def _tool_spawn_subagent(
        self,
        kind: str,
        goal: str,
        url: str,
        hints: str | None = None,
        extraction_slug: str | None = None,
    ) -> dict:
        if self.depth >= MAX_SUBAGENT_DEPTH:
            return {
                "error": f"subagent recursion cap reached (depth={self.depth} >= {MAX_SUBAGENT_DEPTH})"
            }
        if kind not in ("strong", "explorer"):
            return {
                "error": f"unknown subagent kind: {kind!r} (expected 'strong' or 'explorer')"
            }

        from core.agent import StrongAgent, _subagent_run_dir  # local import to avoid cycle

        if kind == "strong":
            sub = StrongAgent(
                url=url,
                goal=goal,
                hints=hints,
                parent_run_dir=self.run_dir,
                depth=self.depth + 1,
                max_iterations=MAX_SUBAGENT_STRONG_ITERATIONS,
                no_reasoning=self.no_reasoning,
                fresh=self.fresh,
            )
            out = sub.run()
            self.subagent_runs.append(
                {"kind": "strong", "url": url, "goal": goal, "output": out}
            )
            return {
                "kind": "strong",
                "success": out.get("success"),
                "summary": out.get("summary"),
                "data": out.get("data"),
                "strategy": out.get("strategy"),
                "cost": out.get("cost"),
            }

        # kind == "explorer"
        if not extraction_slug:
            return {"error": "extraction_slug is required when kind='explorer'"}
        # This read is required for the sub-explorer extraction_strategy context
        # for now, same as it is passed into the Explorer's own __init__.
        if self.fresh:
            if extraction_slug != self.slug:
                return {
                    "error": (
                        f"fresh mode — only this run's strategy ({self.slug!r}) "
                        "is available to sub-explorers"
                    )
                }
            strategy = dict(self.extraction_strategy or {})
        else:
            try:
                strategy = memory_manager.read_strategy(extraction_slug)
            except Exception as e:
                return {
                    "error": (
                        f"could not read strategy {extraction_slug!r}: "
                        f"{type(e).__name__}: {e}"
                    )
                }
            if not strategy.get("py") and not strategy.get("md"):
                return {
                    "error": (
                        f"no saved strategy named {extraction_slug!r}; "
                        "nothing for the explorer to find peers for"
                    )
                }

        sub_dir = _subagent_run_dir(self.run_dir, "explorer", url)
        sub = Explorer(
            seed_url=url,
            slug=extraction_slug,
            goal=goal,
            hint=hints,
            extraction_strategy={"py": strategy.get("py"), "md": strategy.get("md")},
            run_dir=sub_dir,
            depth=self.depth + 1,
            max_iterations=MAX_SUBAGENT_EXPLORER_ITERATIONS,
            no_reasoning=self.no_reasoning,
            fresh=self.fresh,
        )
        out = sub.run()
        self.subagent_runs.append(
            {"kind": "explorer", "url": url, "slug": extraction_slug, "output": out}
        )
        return {
            "kind": "explorer",
            "success": out.get("success"),
            "summary": out.get("summary"),
            "urls": out.get("urls"),
            "saved": out.get("saved"),
            "cost": out.get("cost"),
        }

    # ------------------------------------------------------------------
    # Tool dispatch & progress announcements
    # ------------------------------------------------------------------

    def _dispatch(self, name: str, args: dict) -> dict:
        handlers = {
            "fetch_url": self._tool_fetch_url,
            "fetch_sitemap": self._tool_fetch_sitemap,
            "run_discover_code": self._tool_run_discover_code,
            "run_scratch_code": self._tool_run_scratch_code,
            "sample_extract": self._tool_sample_extract,
            "ask_user": self._tool_ask_user,
            "save_explore_strategy": self._tool_save_explore_strategy,
            "read_cached_explore_strategy": self._tool_read_cached_explore_strategy,
            "read_memory": self._tool_read_memory,
            "create_memory": self._tool_create_memory,
            "append_memory": self._tool_append_memory,
            "list_docs": self._tool_list_docs,
            "view_doc": self._tool_view_doc,
            "grep_doc": self._tool_grep_doc,
            "spawn_subagent": self._tool_spawn_subagent,
        }
        h = handlers.get(name)
        if h is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return h(**args)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def _announce_tool_call(self, name: str, args: dict) -> None:
        if name == "fetch_url":
            self._info(f"→ fetch_url {args.get('url', '')}")
        elif name == "fetch_sitemap":
            self._info(f"→ fetch_sitemap {args.get('url', '')}")
        elif name == "run_discover_code":
            self._info(f"→ run_discover_code (attempt {self.attempt_n + 1})")
        elif name == "run_scratch_code":
            self._info(f"→ run_scratch_code (probe {self.scratch_n + 1})")
        elif name == "sample_extract":
            self._info(f"→ sample_extract {args.get('url', '')}")
        elif name == "save_explore_strategy":
            self._info(f"→ save_explore_strategy {self.slug}.explore")
        elif name == "ask_user":
            self._info(f"→ ask_user {progress.truncate(args.get('question', ''), 100)}")
        elif name == "spawn_subagent":
            self._info(
                f"→ spawn_subagent kind={args.get('kind')} url={args.get('url', '')}"
            )
        elif name == "read_cached_explore_strategy":
            self._info(f"→ read_cached_explore_strategy {args.get('slug', '')}")
        elif name == "read_memory":
            self._info(f"→ read_memory {args.get('name', '')}")
        elif name == "create_memory":
            self._info(
                f"→ create_memory {args.get('name', '')} :: {args.get('heading', '')}"
            )
        elif name == "append_memory":
            self._info(
                f"→ append_memory {args.get('name', '')} :: {args.get('heading', '')}"
            )
        elif name == "list_docs":
            self._info("→ list_docs")
        elif name == "view_doc":
            self._info(
                f"→ view_doc {args.get('category', '')}/{args.get('doc_id', '')} "
                f"chunk={args.get('offset', 0)}"
            )
        elif name == "grep_doc":
            self._info(
                f"→ grep_doc {args.get('category', '')}/{args.get('doc_id', '')} "
                f"/{progress.truncate(args.get('pattern', ''), 40)}/ "
                f"skip={args.get('skip', 0)}"
            )
        else:
            self._info(f"→ {name}")

    def _announce_tool_result(self, name: str, args: dict, result: dict) -> None:
        if isinstance(result, dict) and "error" in result:
            self._warning(f"  {name} → error: {progress.truncate(result['error'])}")
            return
        if name == "fetch_url":
            status = result.get("status_code") if isinstance(result, dict) else "?"
            self._debug(f"  fetch_url → {status}")
        elif name == "fetch_sitemap":
            n = result.get("url_count", 0)
            src = result.get("source")
            trunc = " (truncated)" if result.get("truncated") else ""
            self._debug(f"  fetch_sitemap → {n} URL(s) via {src}{trunc}")
        elif name == "run_discover_code":
            sandbox_status = result.get("status")
            discover_status = result.get("discover_status")
            if sandbox_status != "ok":
                # The container itself failed (crash, timeout).
                self._warning(
                    f"  discover attempt {self.attempt_n} → sandbox: {sandbox_status}"
                )
            elif discover_status == "error":
                # Container ran fine, but discover() reported its own failure.
                self._warning(
                    f"  discover attempt {self.attempt_n} → error: "
                    f"{progress.truncate(result.get('reason') or '', 200)}"
                )
            else:
                self._debug(
                    f"  discover attempt {self.attempt_n} → ok "
                    f"({result.get('url_count', 0)} URL(s), doc={result.get('doc_id')})"
                )
        elif name == "run_scratch_code":
            trunc = " (logs truncated)" if result.get("logs_truncated") else ""
            self._debug(
                f"  scratch probe {self.scratch_n} → {result.get('status')}{trunc}"
            )
        elif name == "sample_extract":
            sandbox_status = result.get("status")
            sr = result.get("result") if isinstance(result, dict) else None
            ok = (
                sandbox_status == "ok"
                and isinstance(sr, dict)
                and sr.get("status") == "ok"
                and validator.has_meaningful_data(sr.get("data"))
            )
            self._debug(f"  sample_extract → {'ok' if ok else 'failed'}")
        elif name == "read_memory":
            body = result.get("body") or ""
            self._debug(f"  read_memory → {len(body)} chars")
        elif name in ("create_memory", "append_memory"):
            saved = result.get("saved")
            self._debug(f"  {name} → {saved if saved else result.get('note')}")
        elif name == "save_explore_strategy":
            self._debug(f"  saved → {result.get('saved')}")
        elif name == "ask_user":
            self._debug(
                f"  ask_user → answered={result.get('answered')} ({result.get('reason', '')})"
            )
        elif name == "spawn_subagent":
            self._debug(
                f"  subagent done success={result.get('success')} "
                f"summary={progress.truncate(result.get('summary', ''))}"
            )

    # ------------------------------------------------------------------
    # Run loop helpers
    # ------------------------------------------------------------------

    def _write_output(self, out: dict, *, ensure_ascii: bool = False) -> None:
        (self.run_dir / "explore_output.json").write_text(
            json.dumps(out, indent=2, default=str, ensure_ascii=ensure_ascii),
            encoding="utf-8",
        )

    def _diagnose_empty_finish(
        self,
        doc_id: str | None,
        doc_category: str,
        doc_error: str | None,
        raw_line_count: int,
        filter_stats: dict,
    ) -> tuple[bool, str, str | None]:
        """Classify why finish(success=True) resolved to zero usable URLs.

        Returns ``(retryable, why, fix)``. Only model-fixable mistakes are
        retried; filter rejections are reported honestly instead of nudging the
        model to narrow its discover() strategy around an opinionated host rule.
        """
        if not doc_id:
            return (
                True,
                "finish(success=True) carried no urls_doc_id, so there was no URL list to read",
                (
                    "call finish again with urls_doc_id and urls_doc_category from "
                    "the run_discover_code result whose URL list you are standing "
                    "behind; or finish with success=false if you have none"
                ),
            )
        if doc_error and not (
            docs_store.is_doc_id(doc_id) and docs_store.is_doc_id(doc_category)
        ):
            # Malformed reference (e.g. serialized arguments stuffed inside a
            # doc_id string). Name the exact field that failed so the model can
            # fix it on the next turn.
            if not docs_store.is_doc_id(doc_id):
                bad_field, bad_value = "urls_doc_id", doc_id
            else:
                bad_field, bad_value = "urls_doc_category", doc_category
            if _SERIALIZED_ARGS_RE.search(str(bad_value)):
                why = (
                    f"{bad_field} {bad_value!r} is not a doc id — other "
                    f"arguments appear to have been written inside it"
                )
            else:
                why = (
                    f"{bad_field} {bad_value!r} is not a doc id — an id is "
                    f"lowercase letters, digits and underscores, nothing else"
                )
            fix = (
                f"pass {bad_field} on its own, exactly as the result envelope "
                "showed it and nothing else, with urls_doc_id and "
                "urls_doc_category as separate arguments; then call finish again"
            )
            return True, why, fix
        if doc_error:
            return (
                True,
                f"urls_doc_id {doc_id!r} did not resolve: {doc_error}",
                (
                    "check the doc_id and category against list_docs, then call "
                    "finish again with a discover_result doc from this run"
                ),
            )
        if raw_line_count == 0:
            return (
                True,
                f"the referenced doc {doc_id!r} is empty — it holds no URLs",
                (
                    "a discover attempt that timed out or crashed still leaves an "
                    "empty result doc; reference an attempt that returned URLs, or "
                    "finish with success=false"
                ),
            )
        # URLs resolved, and filter_explore_urls dropped all of them.
        return (
            False,
            f"all {raw_line_count} URLs in {doc_id!r} were dropped by the explore filter: {filter_stats}",
            None,
        )

    def _handle_finish(self, tc, messages: list[dict]) -> dict | None:
        """Process a ``finish`` tool call.

        Returns the final run result dict when the run ends, or ``None`` if a
        malformed-args or retryable tool message was appended to ``messages``.
        """
        raw = tc.function.arguments or "{}"
        args, err = parse_tool_arguments(raw)
        if err is not None:
            messages.append(self._handle_malformed_tool_args(tc, raw, err))
            return None

        self._log("finish", json.dumps(args, indent=2, ensure_ascii=False)[:4000])

        # Read the URL list back from the referenced discover result doc rather
        # than from an inline array — the model passes a pointer, not the data.
        doc_id = args.get("urls_doc_id")
        doc_category = (
            args.get("urls_doc_category")
            or docs_store.category_for("discover_result", self.docs_ns)
        )
        urls: list[str] = []
        doc_error = None
        if doc_id:
            try:
                urls = docs_store.read_doc_lines(self.run_dir, doc_category, doc_id)
            except ValueError as e:
                doc_error = str(e)

        raw_line_count = len(urls)
        urls, filter_stats = filter_explore_urls(urls, self.seed_url)
        self._debug(
            f"filtered {filter_stats['input']} → {filter_stats['output']} URLs "
            f"(dedup={filter_stats['dropped_dup']}, seed={filter_stats['dropped_seed']}, "
            f"off_domain={filter_stats['dropped_off_domain']}, "
            f"invalid={filter_stats['dropped_invalid']})"
        )

        # Trust the model's success flag; warn (or give bounded retry) if it
        # claims success without resolvable URLs.
        success = bool(args.get("success"))
        if success and not urls:
            retryable, why, fix = self._diagnose_empty_finish(
                doc_id, doc_category, doc_error, raw_line_count, filter_stats
            )
            if retryable and self.finish_retries < MAX_FINISH_RETRIES:
                self.finish_retries += 1
                self._warning(
                    f"finish: no usable URL list "
                    f"({self.finish_retries}/{MAX_FINISH_RETRIES}) — asking again: {why}"
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({
                        "error": "not finished",
                        "why": why,
                        "fix": fix,
                    }),
                })
                return None
            if retryable:
                self._warning(
                    f"finish: success downgraded after {self.finish_retries} retries — {why}"
                )
            else:
                self._warning(f"finish: success downgraded — {why}")
            success = False

        self._info(
            f"finish: success={success} urls={len(urls)} "
            f"summary={progress.truncate(args.get('summary', ''))}"
        )
        self_cost = self.cost.summary()
        rolled = aggregate_cost(self_cost, self.subagent_runs)
        out = {
            "success": success,
            "via": "explorer",
            "slug": self.slug,
            "urls": urls,
            "summary": args.get("summary", ""),
            "filter_stats": filter_stats,
            "saved": self.last_saved,
            "cost": rolled,
            "cost_self": self_cost,
            "subagents": self.subagent_runs,
        }
        self._write_output(out)
        return out

    def _execute_tool_call(self, tc, messages: list[dict]) -> None:
        """Parse, log, dispatch, and record a single non-finish tool call."""
        raw = tc.function.arguments or "{}"
        args, err = parse_tool_arguments(raw)
        if err is not None:
            messages.append(self._handle_malformed_tool_args(tc, raw, err))
            return

        reasoning, subagent_considered = extract_reasoning_fields(args)
        if reasoning and not self.no_reasoning:
            self._debug(f"  ↳ reasoning: {reasoning}")
            self._log(f"Reasoning ({tc.function.name})", reasoning)

        self._announce_tool_call(tc.function.name, args)

        if subagent_considered and not self.no_reasoning:
            self._debug(f"  ↳ subagent_considered: {subagent_considered}")
            self._log(f"Subagent considered ({tc.function.name})", subagent_considered)

        result = self._dispatch(tc.function.name, args)
        self._announce_tool_result(tc.function.name, args, result)
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps(result, default=str),
        })

        log_body = json.dumps(result, default=str, indent=2, ensure_ascii=False)
        if len(log_body) > 4000 and tc.function.name in {
            "run_discover_code",
            "fetch_url",
            "sample_extract",
        }:
            log_body = log_body[:4000] + "\n\n... [truncated]"
        else:
            log_body = log_body[:4000]
        self._log(f"Tool result: {tc.function.name}", log_body)

    # ------------------------------------------------------------------
    # Main agent loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        messages = self._build_messages()
        self._log(
            "System + initial user",
            messages[0]["content"][:2000] + "\n\n---\n\n" + messages[1]["content"][:2000],
        )
        self._info(
            f"start seed={self.seed_url} slug={self.slug} (max {self.max_iterations} iter)"
        )

        iteration = 0
        llm_error = None
        while iteration < self.max_iterations:
            iteration += 1
            self._info(f"iteration {iteration}/{self.max_iterations} — calling LLM…")
            t0 = time.time()
            tools = self._tools_schema(iteration)
            try:
                response = chat(
                    self.client,
                    model=STRONG_MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    tracker=self.cost,
                )
            except RuntimeError as e:
                llm_error = str(e)
                self._warning(
                    f"LLM call failed irrecoverably: {progress.truncate(llm_error)} — ending run"
                )
                break

            msg = response.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))

            text_part = msg.content or ""
            self._last_assistant_text = text_part
            tc_summary = format_tool_call_summary(msg.tool_calls)
            elapsed = time.time() - t0
            self._log(
                f"Iteration {iteration} (assistant, {elapsed:.1f}s)",
                f"{text_part}\n\nTool calls:\n{tc_summary}",
            )
            self._info(
                f"iteration {iteration} → {len(msg.tool_calls or [])} tool call(s) in {elapsed:.1f}s"
            )

            if not msg.tool_calls:
                self._info("(no tool call — nudging to continue)")
                messages.append({
                    "role": "user",
                    "content": "Please continue by calling a tool. If finished, call finish().",
                })
                tool_calls = []
            else:
                tool_calls = msg.tool_calls

            for tc in tool_calls:
                if tc.function.name == "finish":
                    out = self._handle_finish(tc, messages)
                    if out is not None:
                        return out
                    continue
                self._execute_tool_call(tc, messages)

            if iteration >= self.max_iterations and self.depth == 0:
                self_cost = self.cost.summary()
                rolled = aggregate_cost(self_cost, self.subagent_runs)
                extra = prompt_extend_iterations(
                    label="explorer",
                    iteration=iteration,
                    attempt_n=self.attempt_n,
                    last_assistant_text=self._last_assistant_text,
                    last_saved=self.last_saved,
                    cost_self=self_cost,
                    cost_rolled=rolled,
                )
                if extra > 0:
                    self.max_iterations += extra
                    self._info(
                        f"extended max_iterations by {extra} → {self.max_iterations}"
                    )

        summary = (
            f"LLM call failed irrecoverably: {llm_error}"
            if llm_error
            else f"Hit max_iterations={self.max_iterations} without finishing"
        )
        self._warning(summary)
        self_cost = self.cost.summary()
        rolled = aggregate_cost(self_cost, self.subagent_runs)
        out = {
            "success": False,
            "via": "explorer",
            "slug": self.slug,
            "urls": [],
            "summary": summary,
            "saved": self.last_saved,
            "cost": rolled,
            "cost_self": self_cost,
            "subagents": self.subagent_runs,
        }
        self._write_output(out, ensure_ascii=True)
        return out
