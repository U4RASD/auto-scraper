"""Explore-side cache dispatcher —  two-tier candidate selection.

Tier 0 (no LLM): if strategies/<slug>.explore.py exists, run the full
Explore Strategy Validation Flow (ESVP) on it first — the common happy
path stays at zero selection cost.

Tier 1 (moderate LLM, only on a Tier-0 miss or failure): read the catalog
of ALL explore tool cards and pick up to MAX_EXPLORE_CANDIDATES alternate
slugs to try, in ranked order. Cross-slug borrowing is safe because
discover() is slug-agnostic — it only returns URLs — and sample
validation always runs against the *current* extraction slug plus the
semantic judge, so a borrowed strategy that found the wrong pages cannot
silently succeed.

Every attempt (Tier 0 and Tier 1) goes through the same ESVP and is
recorded in an `attempts` trail with a descriptive outcome:

  - reusable  — all samples passed (terminal success)
  - adaptable — discover() produced a non-empty filtered URL list but
                >=1 sample failed (structurally alive, goal/site-drifted)
  - broken    — sandbox error, discover returned an error status, or an
                empty / fully-filtered URL list

The labels are descriptive only: nothing is withheld from the Explorer
based on them. On total miss the trail is returned in the failure payload
and main.py threads it into the Explorer as escalation context (mirroring
Router -> StrongAgent `prior_attempts`). The router never writes or edits
strategy code — it selects, runs, validates, classifies, and reports.
"""
import json
import logging
from urllib.parse import urlparse

from openai import OpenAIError

from config import EXPLORE_SAMPLE_SIZE, MAX_EXPLORE_CANDIDATES, MODERATE_MODEL
from core import memory_manager, progress, semantic_judge, validator
from core.llm import CostTracker, chat, make_client
from core.sandbox import run_explore_strategy, run_strategy
from core.url_utils import filter_explore_urls


EXPLORE_CONFIDENCE_BUMP_SUCCESS = 0.05
EXPLORE_CONFIDENCE_BUMP_FAILURE = -0.15

_SELECTOR_SYSTEM_PROMPT = """\
You are AutoScraper's explore-candidate selector. The exact-slug cached
explore strategy for this run is missing or just failed sample validation.
Given the seed URL, the extraction goal, and a catalog of ALL saved explore
strategies, pick which alternates to try and in what order. You do not fetch
pages or write code; you only choose candidates.

An explore strategy's discover() only returns same-domain URLs — it is
independent of the extraction strategy it was saved alongside. Picking a
candidate paired with a DIFFERENT extraction slug is acceptable and expected:
every candidate is re-validated by running the CURRENT extraction strategy
plus a semantic judge on sampled URLs, so a wrong pick cannot silently
succeed. Prefer plausible long-shots over no_match.

Ranking heuristics, in order of strength:
1. The seed URL's domain appears in a strategy's `validated_on`.
2. `target_page_type` aligns with the explore hint / extraction goal.
3. `site_type` matches the URL pattern (e.g. shopify_product for a Shopify URL).
4. Higher `confidence` — but a domain match at low confidence beats a
   no-match at high confidence.

Never pick an already-tried slug. Return at most %d
candidates, ranked. Call exactly one tool: select_candidates or no_match.
""" % MAX_EXPLORE_CANDIDATES

_SELECTOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "select_candidates",
            "description": "Ranked list of explore-strategy slugs to try in order. Pick at most %d." % MAX_EXPLORE_CANDIDATES,
            "parameters": {
                "type": "object",
                "properties": {
                    "slugs": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string"},
                },
                "required": ["slugs", "reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "no_match",
            "description": "No saved explore strategy is worth trying. Escalate to the Explorer.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


def _hints_dict(hints: str | None) -> dict | None:
    return {"text": hints} if hints else None


def _sample_positions(n: int, k: int) -> list[int]:
    """Deterministic sample positions: first, middle, last, then quartiles."""
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    if k == 2:
        return [0, n // 2]
    positions = [0, n // 2, n - 1]
    for extra in range(k - 3):
        positions.append(((extra + 1) * n) // (k - 2))
    return sorted(set(positions))[:k]


class ExploreRouter:
    def __init__(self, slug: str, seed_url: str, goal: str, hints: str | None = None):
        self.slug = slug
        self.seed_url = seed_url
        self.goal = goal
        self.hints = hints
        self.client = make_client()
        self.cost = CostTracker()
        self.logger = logging.getLogger("explore-router")

    def _info(self, msg: str) -> None:
        self.logger.info("[explore-router] %s", msg)

    def _debug(self, msg: str) -> None:
        self.logger.debug("[explore-router] %s", msg)

    def _warning(self, msg: str) -> None:
        self.logger.warning("[explore-router] %s", msg)
        
    def _domain(self) -> str:
        return (urlparse(self.seed_url).hostname or "").lower()

    # ---- ESVF: sample validation (unchanged semantics) ----

    def _validate_sample(self, url: str) -> tuple[bool, str | None]:
        """Validate one sample URL with the CURRENT extraction strategy.

        this always runs `self.slug` — the extraction slug this
        router was constructed with — never the candidate explore strategy's
        paired extraction slug. That is what makes cross-slug borrowing safe:
        a borrowed discover() that found the wrong pages fails right here.

        Two gates: (1) the cheap structural check — the strategy ran ok and
        returned non-blank data; (2) the semantic judge — the data plausibly
        satisfies the goal (catches goal-specific partial extractions, e.g. a
        title was found but the per-level body the goal asked for is empty).
        The judge runs only when the cheap gate passes, so blank samples cost
        no LLM call.
        """
        ext = run_strategy(self.slug, url, self.goal, _hints_dict(self.hints))
        if ext.get("status") != "ok":
            return False, f"sandbox: {ext.get('status')}"
        strategy_return = ext.get("result") or {}
        if not isinstance(strategy_return, dict):
            return False, "non_dict_return"
        if strategy_return.get("status") != "ok":
            return False, f"strategy_error: {strategy_return.get('reason')}"
        data = strategy_return.get("data")
        if not validator.has_meaningful_data(data):
            return False, "empty_data"
        accept, judge_reason = semantic_judge.judge(
            self.client,
            self.cost,
            data=data,
            goal=self.goal,
            url=url,
            hints=self.hints,
        )
        if not accept:
            return False, f"semantic_reject: {judge_reason}"
        return True, judge_reason

    # ---- Explore Strategy Validation Flow: full attempt on one explore-strategy slug ----

    def _attempt(self, explore_slug: str, *, speculative: bool) -> dict:
        """Run the full ESVF on one cached explore strategy and classify it.

        Returns an attempt record:
          slug, outcome (reusable|adaptable|broken), reason (str|None),
          speculative, pass_rate, sample_results, filter_stats, urls, notes.
        Confidence bump/knock on the explore card happens here.
        """
        self._info(f"running cached discover() [{explore_slug}] for {self.seed_url}"
                   + (" (speculative)" if speculative else ""))
        base = {
            "slug": explore_slug,
            "speculative": speculative,
            "pass_rate": 0.0,
            "sample_results": [],
            "filter_stats": None,
            "urls": [],
            "notes": None,
        }

        sandbox_out = run_explore_strategy(explore_slug, self.seed_url, _hints_dict(self.hints))
        if sandbox_out.get("status") != "ok":
            self._warning(f"  [{explore_slug}] sandbox error: {sandbox_out.get('status')}")
            self._knock(explore_slug)
            return {**base, "outcome": "broken", "reason": f"sandbox_error: {sandbox_out.get('status')}"}

        discover_return = sandbox_out.get("result") or {}
        if not isinstance(discover_return, dict) or discover_return.get("status") != "ok":
            detail = discover_return.get("reason") if isinstance(discover_return, dict) else discover_return
            self._warning(f"  [{explore_slug}] discover returned error: {detail}")
            self._knock(explore_slug)
            return {**base, "outcome": "broken", "reason": f"discover_returned_error: {detail}"}

        urls = discover_return.get("urls")
        if isinstance(urls, str):
            urls = [urls]
        elif not isinstance(urls, list):
            urls = []
        urls, filter_stats = filter_explore_urls(urls, self.seed_url)
        base["filter_stats"] = filter_stats
        base["notes"] = discover_return.get("notes")
        self._debug(
            f"  [{explore_slug}] filtered {filter_stats['input']} → {filter_stats['output']} URLs "
            f"(dedup={filter_stats['dropped_dup']}, seed={filter_stats['dropped_seed']}, "
            f"off_domain={filter_stats['dropped_off_domain']}, invalid={filter_stats['dropped_invalid']})",
        )
        if not urls:
            self._debug(f"  [{explore_slug}] discover returned empty URL list")
            self._knock(explore_slug)
            return {**base, "outcome": "broken", "reason": "empty_url_list"}
        base["urls"] = urls

        sample_positions = _sample_positions(len(urls), EXPLORE_SAMPLE_SIZE)
        sample_urls = [urls[i] for i in sample_positions]
        self._info(f"  [{explore_slug}] sample-validating {len(sample_urls)} URL(s) with strategy {self.slug}")
        sample_results = []
        passed_count = 0
        for i, u in enumerate(sample_urls, start=1):
            self._debug(f"    sample [{i}/{len(sample_urls)}] {u}")
            passed, reason = self._validate_sample(u)
            detail = f": {progress.truncate(reason, 80)}" if not passed and reason else ""
            self._debug(f"      → {'ok' if passed else 'failed'}{detail}")
            sample_results.append({"url": u, "passed": passed, "reason": None if passed else reason})
            if passed:
                passed_count += 1
        base["sample_results"] = sample_results
        base["pass_rate"] = round(passed_count / len(sample_urls), 3) if sample_urls else 0.0

        if passed_count < len(sample_urls):
            self._info(f"  [{explore_slug}] sample validation failed ({passed_count}/{len(sample_urls)})")
            self._knock(explore_slug)
            return {**base, "outcome": "adaptable", "reason": "sample_validation_failed"}

        self._info(f"  [{explore_slug}] all samples passed (confidence +{EXPLORE_CONFIDENCE_BUMP_SUCCESS})")
        memory_manager.update_explore_card(
            explore_slug,
            confidence_delta=EXPLORE_CONFIDENCE_BUMP_SUCCESS,
            add_validated_domain=self._domain(),
        )
        return {**base, "outcome": "reusable", "reason": None}

    def _knock(self, explore_slug: str) -> None:
        """ failure knock, same as the extraction Router."""
        memory_manager.update_explore_card(explore_slug, confidence_delta=EXPLORE_CONFIDENCE_BUMP_FAILURE)


    def _select_candidates(self, already_tried: str | None) -> tuple[list[str], str]:
        catalog = memory_manager.list_explore_strategies()
        catalog = [c for c in catalog if c["slug"] != already_tried]
        if not catalog:
            return [], "explore catalog is empty (after excluding already-tried slugs)"

        catalog_slugs = {c["slug"] for c in catalog}
        catalog_text = "\n".join(
            f"- slug={c['slug']} site_type={c['site_type']} "
            f"target_page_type={c['target_page_type']} method={c['method']} "
            f"confidence={c['confidence']} validated_on={c['validated_on']}"
            for c in catalog
        )
        user_msg = (
            f"Seed URL: {self.seed_url}\n"
            f"Domain: {self._domain()}\n"
            f"Extraction goal: {self.goal}\n"
            f"Explore hint: {self.hints or '(none)'}\n"
            f"Current extraction slug: {self.slug}\n"
            f"Already tried (do NOT pick): {already_tried or '(none)'}\n\n"
            f"Explore strategy catalog:\n{catalog_text}"
        )
        try:
            response = chat(
                self.client,
                model=MODERATE_MODEL,
                messages=[
                    {"role": "system", "content": _SELECTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                tools=_SELECTOR_TOOLS,
                tool_choice="required",
                tracker=self.cost,
            )
        except (RuntimeError, OpenAIError) as e:
            return [], f"selector LLM call failed: {type(e).__name__}: {progress.truncate(str(e), 120)}"
        msg = response.choices[0].message
        if not msg.tool_calls:
            return [], "selector LLM returned no tool call"
        tc = msg.tool_calls[0]
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError as e:
            return [], f"selector LLM emitted malformed tool-call JSON: {progress.truncate(str(e), 120)}"
        if not isinstance(args, dict):
            return [], f"selector LLM emitted malformed tool-call args: expected object, got {type(args).__name__}"
        if tc.function.name == "no_match":
            return [], str(args.get("reason") or "no_match")
        if tc.function.name != "select_candidates":
            return [], f"selector LLM called unexpected tool: {tc.function.name!r}"
        raw_slugs = args.get("slugs")
        if not isinstance(raw_slugs, list):
            return [], f"selector LLM returned non-list slugs: {type(raw_slugs).__name__}"
        slugs = []
        for s in raw_slugs:
            if not isinstance(s, str) or not s:
                continue
            if s == already_tried:  
                continue
            if s not in catalog_slugs:  # hallucination guard
                self._warning(f"selector picked unknown slug {s!r} — dropped")
                continue
            if s not in slugs:
                slugs.append(s)
        return slugs[:MAX_EXPLORE_CANDIDATES], str(args.get("reasoning") or "")

    # ---- payloads ----

    def _success_payload(self, attempt: dict, attempts: list[dict], selector_reason: str | None) -> dict:
        return {
            "success": True,
            "via": "explore_router",
            "slug": self.slug,                    # current extraction slug
            "explore_slug": attempt["slug"],      # slug that actually did the exploring (may differ)
            "urls": attempt["urls"],
            "sample_validated": [r["url"] for r in attempt["sample_results"] if r["passed"]],
            "sample_results": attempt["sample_results"],
            "notes": attempt["notes"],
            "filter_stats": attempt["filter_stats"],
            "attempts": attempts,
            "selector_reason": selector_reason,
            "cost": self.cost.summary(),
        }

    def _failure_payload(self, reason: str, attempts: list[dict], selector_reason: str | None) -> dict:
        # Deliberately no strategy code and no repair seed here: the Explorer
        # reads code lazily via its read_cached_explore_strategy tool.
        return {
            "success": False,
            "via": "explore_router",
            "reason": reason,
            "slug": self.slug,
            "attempts": attempts,
            "selector_reason": selector_reason,
            "cost": self.cost.summary(),
        }

    # ---- main entry ----

    def run(self) -> dict:
        attempts: list[dict] = []
        tried: str | None = None 
        selector_reason: str | None = None

        # Tier 0 — exact-slug fast path. No LLM selection call is made here;
        # the selector runs only after a Tier-0 miss or failure.
        self._info(f"checking cached explore for slug={self.slug}")
        if memory_manager.has_explore_strategy(self.slug):
            attempt = self._attempt(self.slug, speculative=False)
            attempts.append(attempt)
            tried = self.slug
            if attempt["outcome"] == "reusable":
                return self._success_payload(attempt, attempts, selector_reason=None)
            self._info(f"fast path {attempt['outcome']} ({attempt['reason']}) — trying alternates")
        else:
            self._info("no exact-slug explore strategy — trying alternates")

        # Tier 1 — LLM candidate selection over the full explore catalog.
        candidates, selector_reason = self._select_candidates(tried)
        if not candidates:
            log = self._warning if "malformed" in selector_reason else self._info
            log(f"selector: no candidates — {progress.truncate(selector_reason)}")
            reason = "no_candidates" if not attempts else "all_attempts_failed"
            return self._failure_payload(reason, attempts, selector_reason)

        self._info(f"selector picked {len(candidates)} candidate(s): {candidates}")
        for cand in candidates:
            attempt = self._attempt(cand, speculative=True)
            attempts.append(attempt)
            if attempt["outcome"] == "reusable":
                # First full ESVF pass terminates the loop — trying the rest
                # buys nothing and each attempt is expensive.
                return self._success_payload(attempt, attempts, selector_reason)

        self._info("all candidates failed — escalating to Explorer with attempt trail")
        return self._failure_payload("all_attempts_failed", attempts, selector_reason)
