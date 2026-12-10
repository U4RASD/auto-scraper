"""Cache-hit router.

A cheap moderate LLM reads the catalog of saved strategy tool cards, picks
ranked candidates for the new (url, goal) request, runs them in the sandbox,
and validates the output. Returns success on the first hit, otherwise a
trail of failed attempts that the strong agent can use as escalation context.

The router does NOT fetch the page itself — strategies do their own HTTP.
"""
import json
import logging
from urllib.parse import urlparse

from config import MODERATE_MODEL
from core import memory_manager, progress, semantic_judge, validator
from core.llm import CostTracker, chat, make_client
from core.sandbox import run_strategy

CONFIDENCE_BUMP_SUCCESS = 0.05
CONFIDENCE_BUMP_FAILURE = -0.15
MAX_CANDIDATES = 3

_SYSTEM_PROMPT = """\
You are AutoScraper's router. Given a new URL+goal and a catalog of saved
strategies, pick which to try and in what order. You do not fetch the page
or write code; you only choose candidates.

Heuristics:
- Strongest signal: the URL's domain appears in a strategy's `validated_on`.
- Next: site_type matches the URL pattern (e.g., shopify_product for a Shopify URL).
- Goal alignment is required — don't pick a "product" strategy for an "article" goal.
- Prefer higher `confidence`, but a domain-match at low confidence beats no-match at high.
- Return at most %d candidates. Empty = no match worth trying.

Call exactly one tool: select_candidates or no_match.
""" % MAX_CANDIDATES


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "select_candidates",
            "description": "Ranked list of strategy slugs to try in order. Pick at most 3.",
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
            "description": "No saved strategy is worth trying. Escalate to the strong agent.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


class Router:
    def __init__(self, url: str, goal: str, truth: dict | None = None, hints: str | None = None):
        self.url = url
        self.goal = goal
        self.truth = truth
        self.hints = hints
        self.client = make_client()
        self.cost = CostTracker()
        self.logger = logging.getLogger("router")

    def _info(self, msg: str) -> None:
        self.logger.info("[router] %s", msg)

    def _debug(self, msg: str) -> None:
        self.logger.debug("[router] %s", msg)

    def _warning(self, msg: str) -> None:
        self.logger.warning("[router] %s", msg)
        
    def _domain(self) -> str:
        return (urlparse(self.url).hostname or "").lower()

    def _hints_dict(self) -> dict | None:
        return {"text": self.hints} if self.hints else None

    def _select_candidates(self) -> tuple[list[str], str]:
        catalog = memory_manager.list_strategies()
        if not catalog:
            return [], "catalog is empty"

        catalog_text = "\n".join(
            f"- slug={s['slug']} site_type={s['site_type']} goal={s['goal']} "
            f"confidence={s['confidence']} validated_on={s['validated_on']}"
            for s in catalog
        )
        user_msg = (
            f"URL: {self.url}\n"
            f"Domain: {self._domain()}\n"
            f"Goal: {self.goal}\n"
            f"Hints: {self.hints or '(none)'}\n\n"
            f"Strategy catalog:\n{catalog_text}"
        )
        response = chat(
            self.client,
            model=MODERATE_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            tools=_TOOLS,
            tool_choice="required",
            tracker=self.cost,
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return [], "router LLM returned no tool call"
        tc = msg.tool_calls[0]
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError as e:
            return [], f"router LLM emitted malformed tool-call JSON: {progress.truncate(str(e), 120)}"
        if not isinstance(args, dict):
            return [], f"router LLM emitted malformed tool-call args: expected object, got {type(args).__name__}"
        if tc.function.name == "no_match":
            return [], str(args.get("reason") or "no_match")
        raw_slugs = args.get("slugs")
        if not isinstance(raw_slugs, list):
            return [], f"router LLM returned non-list slugs: {type(raw_slugs).__name__}"
        slugs = [s for s in raw_slugs if isinstance(s, str) and s][:MAX_CANDIDATES]
        return slugs, str(args.get("reasoning") or "")

    def _validate(self, sandbox_result: dict) -> tuple[bool, dict | None]:
        """Returns (passed, diff_or_none).

        Failing modes: sandbox didn't run, strategy returned status!=ok,
        data missing/empty, truth-diff didn't match (when truth provided),
        or semantic judge rejected (when truth not provided).
        """
        if sandbox_result.get("status") != "ok":
            return False, {"reason": "sandbox", "detail": sandbox_result.get("status")}
        strategy_return = sandbox_result.get("result") or {}
        if not isinstance(strategy_return, dict):
            return False, {"reason": "non_dict_return"}
        if strategy_return.get("status") != "ok":
            return False, {"reason": "strategy_error", "detail": strategy_return.get("reason")}
        data = strategy_return.get("data")
        if not validator.has_meaningful_data(data):
            return False, {"reason": "empty_data"}
        if self.truth is not None:
            diff = validator.compare_to_truth(data, self.truth)
            if diff["match"]:
                return True, None
            diff["reason"] = "truth_mismatch"
            diff["detail"] = (
                f"missing={diff['missing']} "
                f"wrong={[w['field'] for w in diff['wrong']]}"
            )
            return False, diff
        accept, judge_reason = self._semantic_check(data)
        if not accept:
            return False, {"reason": "semantic_reject", "judge_reason": judge_reason}
        return True, {"reason": "semantic_accept", "judge_reason": judge_reason}

    def _semantic_check(self, data: dict) -> tuple[bool, str]:
        """Moderate-LLM-judged sanity check for the no-truth case. Returns
        (accept, reason). Delegates to the shared semantic judge."""
        return semantic_judge.judge(
            self.client,
            self.cost,
            data=data,
            goal=self.goal,
            url=self.url,
            hints=self.hints,
        )

    def run(self) -> dict:
        self._info(f"picking candidates for {self._domain()}")
        slugs, reasoning = self._select_candidates()
        if not slugs:
            log = self._warning if "malformed" in reasoning else self._info
            log(f"no_match: {progress.truncate(reasoning)}")
            return {
                "success": False,
                "via": "router",
                "candidates": [],
                "router_reason": reasoning,
                "attempts": [],
                "cost": self.cost.summary(),
            }
        self._info(f"picked {len(slugs)} candidate(s): {slugs}")

        attempts: list[dict] = []
        domain = self._domain()
        for slug in slugs:
            self._info(f"→ running {slug} in sandbox")
            sandbox_result = run_strategy(slug, self.url, self.goal, self._hints_dict())
            passed, diff = self._validate(sandbox_result)
            attempts.append({
                "slug": slug,
                "passed": passed,
                "strategy_return": sandbox_result.get("result"),
                "diff": diff,
                "sandbox_status": sandbox_result.get("status"),
            })
            if passed:
                self._info(f"  {slug} → passed (confidence +{CONFIDENCE_BUMP_SUCCESS}, validated_on +{domain})")
                memory_manager.update_strategy_card(
                    slug,
                    confidence_delta=CONFIDENCE_BUMP_SUCCESS,
                    add_validated_domain=domain,
                )
                return {
                    "success": True,
                    "via": "router",
                    "strategy": slug,
                    "data": sandbox_result["result"].get("data"),
                    "candidates": slugs,
                    "router_reason": reasoning,
                    "attempts": attempts,
                    "cost": self.cost.summary(),
                }
            reason = (diff or {}).get("reason", "unknown")
            detail = (diff or {}).get("judge_reason") or (diff or {}).get("detail") or ""
            self._debug(f"  {slug} → failed: {reason} {progress.truncate(detail, 80)}")
            memory_manager.update_strategy_card(slug, confidence_delta=CONFIDENCE_BUMP_FAILURE)

        return {
            "success": False,
            "via": "router",
            "candidates": slugs,
            "router_reason": reasoning,
            "attempts": attempts,
            "cost": self.cost.summary(),
        }
