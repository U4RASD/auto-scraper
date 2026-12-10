"""Strong agent loop.

Uses OpenRouter (OpenAI-compatible API) with tool-calling. The agent explores a
target URL, writes candidate extraction code, runs it in the Docker sandbox,
validates against user-provided truth, iterates, and on success persists a
reusable strategy + lessons learned.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from config import (
    AGENT_DOCS_NS,
    DOC_CHUNK_CHARS,
    DOC_PREVIEW_CHARS,
    DOC_VIEW_MAX_CHUNKS,
    MAX_AGENT_ITERATIONS,
    MAX_FINISH_RETRIES,
    MAX_SUBAGENT_DEPTH,
    MAX_SUBAGENT_EXPLORER_ITERATIONS,
    MAX_SUBAGENT_STRONG_ITERATIONS,
    RUNS_DIR,
    STRONG_MODEL,
)
from core import docs as docs_store
from core import memory_manager, progress, validator
from core.agent_prompts import SYSTEM_PROMPT as _SYSTEM_PROMPT
from core.agent_prompts import TOOLS_SCHEMA
from core.agent_utils import (
    extract_reasoning_fields,
    format_tool_call_summary,
    parse_tool_arguments,
    strip_reasoning_fields,
)
from core.docs import handle_doc
from core.http import fetch_url_summary
from core.iter_extend import prompt_extend_iterations
from core.llm import CostTracker, aggregate_cost, chat, make_client
from core.sandbox import STRATEGY_CONTRACT, run_code


def _slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", s.lower()).strip("_")[:60]


def _new_run_dir(url: str, parent_run_dir: Path | None = None) -> Path:
    host = urlparse(url).hostname or "unknown"
    if parent_run_dir is not None:
        sub_root = parent_run_dir / "subagents"
        sub_root.mkdir(parents=True, exist_ok=True)
        n = sum(1 for _ in sub_root.iterdir()) + 1
        d = sub_root / f"sub{n:02d}_strong_{_slugify(host)}"
        (d / "code_iterations").mkdir(parents=True, exist_ok=True)
        return d
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = RUNS_DIR / f"{stamp}_{_slugify(host)}"
    (d / "code_iterations").mkdir(parents=True, exist_ok=True)
    return d


def _subagent_run_dir(parent_run_dir: Path, kind: str, url: str) -> Path:
    host = urlparse(url).hostname or "unknown"
    sub_root = parent_run_dir / "subagents"
    sub_root.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in sub_root.iterdir()) + 1
    d = sub_root / f"sub{n:02d}_{kind}_{_slugify(host)}"
    (d / ("code_iterations" if kind == "strong" else "explore_iterations")).mkdir(
        parents=True,
        exist_ok=True,
    )
    return d


def _describe_data(data) -> list[str] | None:
    """Describe an extraction's shape for the inline verdict.

    A dict gives its keys. Anything else that has a length gives the count, and
    anything without one is stringified — a strategy's return is freeform, so
    `data` is not always a dict, and calling len() on something unsized used to
    be a crash rather than a log line. None stays None: there is nothing to
    describe.
    """
    if data is None:
        return None
    if isinstance(data, dict):
        return sorted(data.keys())
    if hasattr(data, "__len__"):
        return [f"{len(data)} items"]
    return [str(data)]


class StrongAgent:
    """Tool-calling strong-model agent that learns and validates an extraction strategy."""

    def __init__(
        self,
        url: str,
        goal: str,
        truth: dict | None = None,
        hints: str | None = None,
        prior_attempts: list[dict] | None = None,
        parent_run_dir: Path | None = None,
        depth: int = 0,
        max_iterations: int | None = None,
        no_reasoning: bool = False,
        fresh: bool = False,
    ):
        self.url = url
        self.goal = goal
        self.truth = truth
        self.hints = hints
        self.no_reasoning = no_reasoning
        self.fresh = fresh
        self.prior_attempts = prior_attempts or []
        self.depth = depth
        self.run_dir = _new_run_dir(url, parent_run_dir=parent_run_dir)
        # This agent's doc namespace: its docs live under <run_dir>/docs/
        # agent_docs_<tool>/, separate from anything the Explorer writes into the
        # same run dir, and list_docs shows it only its own.
        self.docs_ns = AGENT_DOCS_NS
        self.max_iterations = max_iterations or MAX_AGENT_ITERATIONS
        self.attempt_n = 0
        self.finish_retries = 0
        self.client = make_client()
        self.cost = CostTracker()
        self._log_lines: list[str] = []
        self.last_saved_slug: str | None = None
        # fresh mode: strategies live here for the duration of the run instead of on disk
        self.fresh_strategies: dict[str, dict] = {}
        self.subagent_runs: list[dict] = []
        self._last_assistant_text: str = ""
        self._write_input()
        self.tools_schema = self._build_tools_schema()
        self.logger = logging.getLogger(self.log_name)

    # -----------------------------------------------------------------------
    # Logging & run bookkeeping
    # -----------------------------------------------------------------------

    @property
    def log_name(self) -> str:
        """Return 'agent' for the main loop, or 'subagent_lvl1', etc."""
        return "agent" if self.depth == 0 else f"subagent_lvl{self.depth}"

    def _info(self, msg: str) -> None:
        self.logger.info("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _debug(self, msg: str) -> None:
        self.logger.debug("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _warning(self, msg: str) -> None:
        self.logger.warning("%s[%s] %s", "  " * self.depth, self.log_name, msg)

    def _write_input(self) -> None:
        payload = {
            "url": self.url,
            "goal": self.goal,
            "truth": self.truth,
            "hints": self.hints,
            "prior_attempts": self.prior_attempts,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "flags": {
                "no_reasoning": self.no_reasoning,
                "fresh": self.fresh,
            },
        }
        (self.run_dir / "input.json").write_text(
            json.dumps(payload, indent=2, default=str),
            encoding="utf-8",
        )

    def _build_tools_schema(self) -> list[dict]:
        if not self.no_reasoning:
            return TOOLS_SCHEMA
        return strip_reasoning_fields(TOOLS_SCHEMA)

    def _log(self, section: str, body: str) -> None:
        self._log_lines.append(f"\n## {section}\n\n{body}\n")
        (self.run_dir / "agent_log.md").write_text("".join(self._log_lines), encoding="utf-8")

    def _handle_malformed_tool_args(self, tc, raw: str, exc: Exception) -> dict:
        """Build a tool-message dict for a tool call whose JSON args failed to parse.

        Logs the failure (both progress + agent_log) and returns the dict that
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

    # -----------------------------------------------------------------------
    # Prompt assembly
    # -----------------------------------------------------------------------

    def _build_messages(self) -> list[dict]:
        # In fresh mode, skip persistent memory and strategies.
        memory_index = [] if self.fresh else memory_manager.list_memories()
        strategy_index = [] if self.fresh else memory_manager.list_strategies()
        hypothesis_rule = (
            ""
            if self.no_reasoning
            else (
                "- Before each tool call, write ONE line stating your hypothesis or what you're checking. "
                "Keep it to a sentence — the user reads tool calls, not essays.\n"
            )
        )
        system = _SYSTEM_PROMPT.format(
            contract=STRATEGY_CONTRACT,
            max_depth=MAX_SUBAGENT_DEPTH,
            hypothesis_rule=hypothesis_rule,
            chunk_chars=DOC_CHUNK_CHARS,
            view_max_chunks=DOC_VIEW_MAX_CHUNKS,
            preview_chars=DOC_PREVIEW_CHARS,
        )
        system += "\n\nMemory index (load body with read_memory):\n"
        for m in memory_index:
            lw = m.get("load_when") or []
            system += f"- {m['name']}: {m['description']} (load_when: {lw})\n"
        system += "\nStrategy index (load body with read_strategy):\n"
        if strategy_index:
            for s in strategy_index:
                system += (
                    f"- {s['slug']}: site_type={s['site_type']} "
                    f"goal={s['goal']} confidence={s['confidence']}\n"
                )
        else:
            system += "(no saved strategies yet)\n"

        user_lines = [f"URL: {self.url}", f"Goal: {self.goal}"]
        if self.hints:
            user_lines.append(f"Hints: {self.hints}")
        if self.truth is not None:
            user_lines.append(
                "Expected output (validate with compare_to_truth):\n"
                f"```json\n{json.dumps(self.truth, indent=2)}\n```"
            )
        else:
            user_lines.append(
                "(No truth provided — judge success by inspecting whether your output satisfies the goal.)"
            )
        if self.prior_attempts:
            trail = "\n".join(
                f"- {a.get('slug')}: passed={a.get('passed')} "
                f"diff={json.dumps(a.get('diff'), default=str)} "
                f"strategy_return={json.dumps(a.get('strategy_return'), default=str)[:500]}"
                for a in self.prior_attempts
            )
            user_lines.append(
                "Router escalated to you after these cache-hit attempts:\n"
                f"{trail}\n\n"
                "If a strategy that previously worked on this domain failed, treat this as REPAIR "
                "(read_strategy first, then patch). If the picks were wrong type entirely, treat as "
                "fresh investigation."
            )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(user_lines)},
        ]

    # -----------------------------------------------------------------------
    # Tool handlers
    # -----------------------------------------------------------------------

    def _tool_read_memory(self, name: str) -> dict:
        if self.fresh:
            return {"name": name, "body": None, "note": "fresh mode — memory not available"}
        return {"name": name, "body": memory_manager.read_memory(name)}

    def _tool_read_strategy(self, slug: str) -> dict:
        if self.fresh:
            found = self.fresh_strategies.get(slug)
            if found:
                return {"slug": slug, **found}
            return {"slug": slug, "note": "fresh mode — persisted strategies not available"}
        return {"slug": slug, **memory_manager.read_strategy(slug)}

    def _tool_fetch_url(self, url: str) -> dict:
        summary = fetch_url_summary(url)
        if "error" in summary:
            return summary
        # Split the summary: the full HTML text is the bulk (funnelled to the
        # doc store when large); the small fields — status, final_url,
        # content_type, title, meta — stay inline as meta. Nothing is parsed or
        # dropped: the page is stored exactly as fetched, head included. Without
        # this a fetched page went into the tool result whole, and the agent
        # loop resent it on every subsequent LLM call.
        html = summary.pop("html", "") or ""
        return handle_doc(html, summary, "fetch_url", self.run_dir, ns=self.docs_ns)

    def _tool_list_docs(self) -> dict:
        return {"docs": docs_store.list_docs(self.run_dir, ns=self.docs_ns)}

    def _tool_view_doc(
        self,
        doc_id: str,
        category: str,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict:
        return docs_store.view_doc(self.run_dir, category, doc_id, offset=offset, limit=limit)

    def _tool_grep_doc(self, doc_id: str, category: str, pattern: str, skip: int = 0) -> dict:
        return docs_store.grep_doc(self.run_dir, category, doc_id, pattern, skip=skip)

    def _tool_run_code(self, code: str) -> dict:
        self.attempt_n += 1
        attempt_path = self.run_dir / "code_iterations" / f"attempt_{self.attempt_n}.py"
        result = run_code(
            code=code,
            url=self.url,
            goal=self.goal,
            hints={"text": self.hints} if self.hints else None,
            path=attempt_path,
        )
        extractions_dir = self.run_dir / "extractions"
        extractions_dir.mkdir(exist_ok=True)
        (extractions_dir / f"iter_{self.attempt_n}.json").write_text(
            json.dumps(result, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

        # Split the sandbox result the same way fetch_url splits a page. The
        # extraction is the bulk — an extracted article body is as big as the
        # page it came from, and it was going into the tool result whole and
        # being resent on every later LLM call. Everything else is the verdict
        # and stays inline: the model needs to know whether the attempt worked
        # and what it produced, not to re-read the payload.
        #
        # The doc holds `data` ALONE — not the strategy's status envelope, not
        # the sandbox's. Two reasons, and both were bugs before this:
        #   - finish() hands back `data`, so a doc holding the envelope meant
        #     the shape on disk was not the shape the caller received, while
        #     the prompt told the model "that doc IS the output".
        #   - a failed attempt used to store the four characters `null`, which
        #     came back from _resolve_result_data as "not an object: NoneType"
        #     — a message about a JSON type, not about the timeout or crash
        #     that actually happened, and indistinguishable from a doc holding
        #     some other non-object.
        # This mirrors the Explorer, whose discover_result doc holds the URL
        # list alone with status/reason inline (see _tool_run_discover_code).
        #
        # force=True so there is ALWAYS a doc_id, however small the result. The
        # model hands that id to finish() instead of retyping the extraction,
        # which is what it was silently failing to do — a 32,000-character
        # transcript extracted correctly and then dropped at the finish step.
        strategy_return = result.get("result")
        strategy_return = strategy_return if isinstance(strategy_return, dict) else {}
        raw_data = strategy_return.get("data")
        # The doc is always a JSON object: {} when the attempt produced no
        # extraction, so a failed attempt resolves cleanly to "no data" instead
        # of to a parse error or a null. As with the Explorer's empty URL list,
        # the doc exists and is readable; it is the meta that says it is empty.
        data = raw_data if isinstance(raw_data, dict) else {}
        # A `data` that is present but not an object is a contract violation
        # (STRATEGY_CONTRACT requires {"status": "ok", "data": {...}}). Coercing
        # it silently would put data_present: true in the envelope beside a doc
        # holding {}, which is the same class of lie this change exists to
        # remove — so name it, and compute the verdict from what was STORED.
        data_contract_error = (
            f"`data` must be an object; this strategy returned "
            f"{type(raw_data).__name__}. Nothing was stored for this attempt — "
            f'nest your extracted fields under "data" and re-run.'
            if raw_data is not None and not isinstance(raw_data, dict)
            else None
        )
        meta = {
            "attempt": self.attempt_n,
            "status": result.get("status"),
            "message": result.get("message"),
            "exit_code": result.get("exit_code"),
            "strategy_status": strategy_return.get("status"),
            "reason": strategy_return.get("reason"),
            "data_keys": _describe_data(data),
            "data_present": validator.has_meaningful_data(data),
            "data_contract_error": data_contract_error,
            "logs": result.get("logs"),
            "logs_empty": result.get("logs_empty"),
            "stderr_bytes": result.get("stderr_bytes"),
        }
        return handle_doc(
            json.dumps(data, default=str, ensure_ascii=False),
            meta,
            "run_code",
            self.run_dir,
            ns=self.docs_ns,
            force=True,
        )

    def _resolve_result_data(self, args: dict) -> tuple[object, str | None]:
        """Read an extraction back out of the result doc the model pointed at.

        Returns (data, error) — error is None on success.

        Two categories resolve, and both hold an extraction as a JSON object:
        a run_code attempt, and a kind="strong" subagent result — which is
        written into THIS agent's store precisely so the parent can hand back
        the child's work without re-running it.

        Nothing else does. An explorer subagent's result is a URL list, and a
        fetched page is markup; neither is an extraction, and both are rejected
        below by shape rather than by name. That is why the checks read as type
        checks: the categories that resolve are the ones whose contract is "a
        JSON object holding `data`", so shape and contract are the same test.

        Used by both finish() and compare_to_truth(): each takes a reference
        to an attempt, never the payload. Retyping was the whole problem — an
        attempt would extract everything correctly and finish would arrive with
        `data` missing, because the model would not copy tens of thousands of
        characters into a tool call.

        The doc holds the extraction itself — `data`, unwrapped, always a
        JSON object and `{}` when the attempt produced none. That is the shape
        Router._validate and main.py read on every later reuse, so what a run
        reports here and what it reports through the router cannot diverge.
        Unwrapping happens at the write (_tool_run_code); there is nothing to
        peel off here.
        """
        doc_id = args.get("data_doc_id")
        category = args.get("data_doc_category")
        if not doc_id or not category:
            return None, "no result referenced (data_doc_id + data_doc_category)"
        try:
            text = docs_store.read_doc_text(self.run_dir, category, doc_id)
        except ValueError as e:
            return None, f"referenced result doc did not resolve: {e}"
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            return None, (
                f"referenced doc is not a run_code result (not valid JSON): {e}. "
                f"finish and compare_to_truth take a doc in the "
                f"{docs_store.category_for('run_code', self.docs_ns)} category. "
                "A subagent result is a doc to read with view_doc/grep_doc, not to "
                "hand back here."
            )
        # _tool_run_code guarantees an object, so this fires only when the model
        # points at a doc some other tool wrote — a fetched page or a subagent
        # result, most likely, since every doc_id looks alike.
        if not isinstance(data, dict):
            return None, (
                f"referenced doc is not a run_code result: expected a JSON object, "
                f"got {type(data).__name__}"
            )
        return data, None

    def _tool_compare_to_truth(
        self,
        data_doc_id: str = "",
        data_doc_category: str = "",
    ) -> dict:
        """Diff a stored attempt against the truth.

        Takes a reference, not the payload: the extraction lives in a doc, so
        asking the model to hand it over here would just move the retyping
        problem from finish to this tool.
        """
        if self.truth is None:
            return {"error": "no truth was provided for this run"}
        data, err = self._resolve_result_data(
            {"data_doc_id": data_doc_id, "data_doc_category": data_doc_category}
        )
        if err:
            return {"error": err}
        # No isinstance check here: _resolve_result_data returns a dict or an
        # error, and a second gate with its own wording is how the two paths
        # drift apart. An empty {} diffs as "every truth field missing", which
        # is the honest answer for an attempt that extracted nothing.
        return validator.compare_to_truth(data, self.truth)

    def _tool_save_strategy(self, slug: str, code: str, tool_card_md: str) -> dict:
        if self.fresh:
            self.fresh_strategies[slug] = {"py": code, "md": tool_card_md}
            self.last_saved_slug = slug
            return {
                "saved": None,
                "note": "fresh mode — strategy kept in memory for this run only, not persisted",
            }
        path = memory_manager.save_strategy(slug, code, tool_card_md)
        self.last_saved_slug = slug
        return {"saved": str(path)}

    def _tool_append_memory(self, name: str, heading: str, body: str) -> dict:
        if self.fresh:
            return {"appended_to": None, "note": "fresh mode — memory not updated"}
        memory_manager.append_memory(name, heading, body)
        return {"appended_to": name}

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
                "error": (
                    f"subagent recursion cap reached "
                    f"(depth={self.depth} >= {MAX_SUBAGENT_DEPTH})"
                )
            }
        if kind not in ("strong", "explorer"):
            return {
                "error": f"unknown subagent kind: {kind!r} (expected 'strong' or 'explorer')"
            }

        if kind == "strong":
            sub = StrongAgent(
                url=url,
                goal=goal,
                hints=hints,
                no_reasoning=self.no_reasoning,
                fresh=self.fresh,
                parent_run_dir=self.run_dir,
                depth=self.depth + 1,
                max_iterations=MAX_SUBAGENT_STRONG_ITERATIONS,
            )
            out = sub.run()
            if self.fresh:
                # Surface the subagent's in-memory saves so the parent can read/spawn on them.
                self.fresh_strategies.update(sub.fresh_strategies)
            self.subagent_runs.append(
                {"kind": "strong", "url": url, "goal": goal, "output": out}
            )
            # The child's extraction is the bulk and goes to a doc, exactly as
            # run_code's does — it was being returned inline, and the parent
            # resends every tool result on every later call, so a child that
            # extracted a long article body put all of it in the parent's
            # context for the rest of the run.
            #
            # The doc is written into the PARENT's store. The child's own docs
            # stay under its run dir (<parent>/subagents/<x>/docs/), which the
            # parent's view_doc cannot reach and should not: those are its
            # working notes. Only the result crosses.
            data = out.get("data")
            data = data if isinstance(data, dict) else {}
            return handle_doc(
                json.dumps(data, default=str, ensure_ascii=False),
                {
                    "kind": "strong",
                    "success": out.get("success"),
                    "summary": out.get("summary"),
                    "strategy": out.get("strategy"),
                    "data_keys": _describe_data(data),
                    "data_present": validator.has_meaningful_data(data),
                },
                "spawn_subagent_strong",
                self.run_dir,
                ns=self.docs_ns,
                force=True,
            )

        # kind == "explorer"
        if not extraction_slug:
            return {"error": "extraction_slug is required when kind='explorer'"}
        if self.fresh:
            strategy = self.fresh_strategies.get(extraction_slug)
            if not strategy:
                return {
                    "error": (
                        "fresh mode — only strategies saved during this run are available; "
                        f"nothing named {extraction_slug!r}"
                    )
                }
        else:
            try:
                strategy = memory_manager.read_strategy(extraction_slug)
            except Exception as e:
                return {
                    "error": f"could not read strategy {extraction_slug!r}: {type(e).__name__}: {e}"
                }
            if not strategy.get("py") and not strategy.get("md"):
                return {
                    "error": (
                        f"no saved strategy named {extraction_slug!r}; "
                        "nothing for the explorer to find peers for"
                    )
                }

        from core.explorer import Explorer  # local import to avoid module-load cycle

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

        # Stored one URL per line, mirroring the Explorer's own discover_result
        # doc rather than run_code's JSON — the payload is a list, so the empty
        # case is an empty doc, and read_doc_lines reads it back. It is NOT a
        # JSON object, so finish() will refuse it; a URL list is something to
        # grep, not something to hand back as an extraction.
        urls = out.get("urls")
        urls = urls if isinstance(urls, list) else []
        return handle_doc(
            "\n".join(str(u) for u in urls),
            {
                "kind": "explorer",
                "success": out.get("success"),
                "summary": out.get("summary"),
                "saved": out.get("saved"),
                "url_count": len(urls),
            },
            "spawn_subagent_explorer",
            self.run_dir,
            ns=self.docs_ns,
            force=True,
        )

    # -----------------------------------------------------------------------
    # Progress announcements & dispatch
    # -----------------------------------------------------------------------

    def _announce_tool_call(self, name: str, args: dict) -> None:
        if name == "fetch_url":
            self._info(f"→ fetch_url {args.get('url', '')}")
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
        elif name == "run_code":
            self._info(f"→ run_code (attempt {self.attempt_n + 1})")
        elif name == "compare_to_truth":
            self._info("→ compare_to_truth")
        elif name == "save_strategy":
            self._info(f"→ save_strategy {args.get('slug', '')}")
        elif name == "append_memory":
            self._info(
                f"→ append_memory {args.get('name', '')} :: "
                f"{progress.truncate(args.get('heading', ''), 80)}"
            )
        elif name == "read_strategy":
            self._info(f"→ read_strategy {args.get('slug', '')}")
        elif name == "read_memory":
            self._info(f"→ read_memory {args.get('name', '')}")
        elif name == "spawn_subagent":
            self._info(f"→ spawn_subagent kind={args.get('kind')} url={args.get('url', '')}")
        else:
            self._info(f"→ {name}")

    def _announce_tool_result(self, name: str, args: dict, result: dict) -> None:
        if isinstance(result, dict) and "error" in result:
            self._warning(f"  {name} → error: {progress.truncate(result['error'])}")
            return
        if name == "fetch_url":
            status = result.get("status_code") if isinstance(result, dict) else "?"
            title = (result.get("title") or "") if isinstance(result, dict) else ""
            doc = (
                f" doc={result.get('category')}/{result.get('doc_id')} "
                f"chunks={result.get('chunk_count')}"
                if isinstance(result, dict) and result.get("doc_id")
                else ""
            )
            self._debug(f"  fetch_url → {status} title={progress.truncate(title, 60)}{doc}")
        elif name == "run_code":
            # Result is the doc envelope: verdict inline, payload in a doc.
            n = result.get("attempt", self.attempt_n)
            doc = f" doc={result.get('category')}/{result.get('doc_id')}"
            if result.get("status") != "ok":
                self._warning(
                    f"  run_code attempt {n} → sandbox: {result.get('status')} "
                    f"{progress.truncate(result.get('message') or '', 80)}"
                )
            elif result.get("data_contract_error"):
                self._warning(f"  run_code attempt {n} → {result.get('data_contract_error')}")
            elif result.get("strategy_status") != "ok":
                self._debug(
                    f"  run_code attempt {n} → {result.get('strategy_status')}: "
                    f"{progress.truncate(result.get('reason') or '', 80)}"
                )
            elif not result.get("data_present"):
                self._debug(f"  run_code attempt {n} → ok but data is empty{doc}")
            else:
                self._debug(f"  run_code attempt {n} → ok keys={result.get('data_keys')}{doc}")
        elif name == "compare_to_truth":
            if result.get("match"):
                self._debug("  truth diff → match")
            else:
                detail = result.get("reason") or result.get("detail") or result
                self._debug(f"  truth diff → mismatch: {progress.truncate(detail, 120)}")
        elif name == "save_strategy":
            self._debug(f"  saved strategy → {result.get('saved')}")
        elif name == "append_memory":
            self._debug(f"  memory updated → {result.get('appended_to')}")
        elif name == "spawn_subagent":
            scale = (
                f"keys={result.get('data_keys')}"
                if result.get("kind") == "strong"
                else f"urls={result.get('url_count')}"
            )
            doc = f" doc={result.get('category')}/{result.get('doc_id')}"
            self._debug(
                f"  subagent done success={result.get('success')} {scale}{doc} "
                f"summary={progress.truncate(result.get('summary', ''))}"
            )

    def _dispatch(self, name: str, args: dict) -> dict:
        handlers = {
            "read_memory": self._tool_read_memory,
            "read_strategy": self._tool_read_strategy,
            "fetch_url": self._tool_fetch_url,
            "list_docs": self._tool_list_docs,
            "view_doc": self._tool_view_doc,
            "grep_doc": self._tool_grep_doc,
            "run_code": self._tool_run_code,
            "compare_to_truth": self._tool_compare_to_truth,
            "save_strategy": self._tool_save_strategy,
            "append_memory": self._tool_append_memory,
            "spawn_subagent": self._tool_spawn_subagent,
        }
        handler = handlers.get(name)
        if handler is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return handler(**args)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    # -----------------------------------------------------------------------
    # Main run loop & finalization
    # -----------------------------------------------------------------------

    def _write_run_outputs(
        self,
        out: dict,
        self_cost: dict,
        rolled: dict,
        *,
        ensure_ascii: bool = False,
    ) -> None:
        (self.run_dir / "output.json").write_text(
            json.dumps(out, indent=2, default=str, ensure_ascii=ensure_ascii),
            encoding="utf-8",
        )
        (self.run_dir / "costs.json").write_text(
            json.dumps({"self": self_cost, "total": rolled}, indent=2),
            encoding="utf-8",
        )

    def _handle_finish(self, tc, args: dict, messages: list[dict]) -> dict | None:
        """Process a ``finish`` tool call. Returns final output dict, or None to retry."""
        self._log("finish", json.dumps(args, indent=2, ensure_ascii=False)[:4000])
        self._info(
            f"finish: success={args.get('success')} "
            f"summary={progress.truncate(args.get('summary', ''))}"
        )

        # A success with nothing in it is not a success. The router applies
        # exactly this check (Router._validate) to every saved strategy on
        # reuse, so an agent that blesses an empty result is blessing something
        # the router will reject later.
        success = bool(args.get("success", False))
        referenced = bool(args.get("data_doc_id") or args.get("data_doc_category"))
        # An honest failure has no result to point at, so don't resolve one and
        # don't complain that it is missing.
        data, data_error = (
            self._resolve_result_data(args) if (success or referenced) else (None, None)
        )

        # A claimed success must point at a resolvable result. When it doesn't,
        # the model has usually just dropped the reference — give it the same
        # self-correction turn a malformed call gets instead of silently
        # downgrading a real extraction. Bounded, so a model that never
        # produces one still terminates.
        if success and not validator.has_meaningful_data(data):
            if self.finish_retries < MAX_FINISH_RETRIES:
                self.finish_retries += 1
                nudge = (
                    data_error
                    or "finish claimed success but the referenced result was empty"
                )
                self._warning(
                    f"finish: no usable result ({self.finish_retries}/{MAX_FINISH_RETRIES}) — asking again"
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({
                        "error": "not finished",
                        "why": nudge,
                        "fix": (
                            "call finish again with data_doc_id and data_doc_category "
                            "from the run_code attempt that produced the output; or "
                            "finish with success=false if you have no valid extraction."
                        ),
                    }),
                })
                return None
            success = False
            data_error = (
                data_error or "finish reported success but no result was ever referenced"
            )
            self._warning(
                f"finish: success downgraded after {self.finish_retries} retries — {data_error}"
            )

        self_cost = self.cost.summary()
        rolled = aggregate_cost(self_cost, self.subagent_runs)
        out = {
            "success": success,
            "data": data,
            "summary": args.get("summary", ""),
            "strategy": self.last_saved_slug,
            "cost": rolled,
            "cost_self": self_cost,
            "subagents": self.subagent_runs,
        }
        if data_error:
            out["data_error"] = data_error
        self._write_run_outputs(out, self_cost, rolled, ensure_ascii=False)
        return out

    def _execute_tool_call(self, tc, args: dict, messages: list[dict]) -> None:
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
        if len(log_body) > 4000 and tc.function.name == "run_code":
            log_body = (
                log_body[:4000]
                + f"\n\n... [truncated; full result at extractions/iter_{self.attempt_n}.json]"
            )
        else:
            log_body = log_body[:4000]
        self._log(f"Tool result: {tc.function.name}", log_body)

    def run(self) -> dict:
        messages = self._build_messages()
        self._log(
            "System + initial user",
            messages[0]["content"][:2000] + "\n\n---\n\n" + messages[1]["content"],
        )
        self._info(f"start url={self.url} (max {self.max_iterations} iter)")

        iteration = 0
        llm_error = None
        while iteration < self.max_iterations:
            iteration += 1
            self._info(f"iteration {iteration}/{self.max_iterations} — calling LLM…")
            t0 = time.time()
            try:
                response = chat(
                    self.client,
                    model=STRONG_MODEL,
                    messages=messages,
                    tools=self.tools_schema,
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

            elapsed = time.time() - t0
            text_part = msg.content or ""
            self._last_assistant_text = text_part
            self._log(
                f"Iteration {iteration} (assistant, {elapsed:.1f}s)",
                f"{text_part}\n\nTool calls:\n{format_tool_call_summary(msg.tool_calls)}",
            )
            self._info(
                f"iteration {iteration} → {len(msg.tool_calls or [])} tool call(s) in {elapsed:.1f}s"
            )
            tool_names = (
                ", ".join(tc.function.name for tc in msg.tool_calls)
                if msg.tool_calls
                else "None"
            )
            self._info(f"tools to call: {tool_names}")
            if text_part:
                self._debug(f"message content: {text_part}")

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
                raw = tc.function.arguments or "{}"
                args, parse_err = parse_tool_arguments(raw)
                if parse_err is not None:
                    messages.append(self._handle_malformed_tool_args(tc, raw, parse_err))
                    continue

                if tc.function.name == "finish":
                    out = self._handle_finish(tc, args, messages)
                    if out is not None:
                        return out
                    continue

                self._execute_tool_call(tc, args, messages)

            # Inside the loop so a granted extension flows back into the while condition.
            if iteration >= self.max_iterations and self.depth == 0:
                self_cost = self.cost.summary()
                rolled = aggregate_cost(self_cost, self.subagent_runs)
                extra = prompt_extend_iterations(
                    label="agent",
                    iteration=iteration,
                    attempt_n=self.attempt_n,
                    last_assistant_text=self._last_assistant_text,
                    last_saved=self.last_saved_slug,
                    cost_self=self_cost,
                    cost_rolled=rolled,
                )
                if extra > 0:
                    self.max_iterations += extra
                    self._info(f"extended max_iterations by {extra} → {self.max_iterations}")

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
            "summary": summary,
            "cost": rolled,
            "cost_self": self_cost,
            "subagents": self.subagent_runs,
        }
        self._write_run_outputs(out, self_cost, rolled, ensure_ascii=True)
        return out
