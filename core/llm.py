"""Thin LLM client wrapper + cost tracker.

Wraps `client.chat.completions.create` so every call:
  - opts into OpenRouter's `usage` field (which includes per-call cost in USD),
  - is recorded into a CostTracker for per-run aggregation.

If OpenRouter doesn't return a cost (some routes, some upstreams), we fall
back to token counts only — the cost field stays 0.
"""
import logging
import sys
import time
from dataclasses import dataclass, field

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from config import (
    LLM_MAX_RETRIES,
    LLM_RETRY_BACKOFF_BASE,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)
from core import progress

# SDK exceptions worth retrying — transient by nature. A BadRequestError /
# AuthenticationError is our fault and is NOT retried (it would just fail N more
# times). Provider errors that arrive as a 200 with an empty `choices` list are
# handled separately in chat() below.
_RETRYABLE_EXCEPTIONS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

# The SDK only names 400/401/403/404/409/422/429 and 5xx; every other status
# arrives as a bare APIStatusError, which is otherwise treated as terminal.
# These two are the exceptions worth another attempt: 408 and 425 describe a
# request that never landed, not one that landed and was refused, and a proxy
# in front of the provider can emit either. Everything else unmapped — 402 out
# of credit chief among them — fails identically on every retry.
_RETRYABLE_STATUS_CODES = (408, 425)


class ContextLimitError(RuntimeError):
    """The request no longer fits the model's context window.

    Subclasses RuntimeError on purpose. StrongAgent and Explorer both catch
    RuntimeError around chat() and use it to end the run cleanly, writing
    output.json and costs.json — a separate exception hierarchy would escape
    both handlers and lose the run's artifacts along with its spend.

    Distinct from a plain RuntimeError so a caller that CAN do something about
    it — trim the transcript, drop an oversized tool result, route to a
    longer-context model — can tell "this conversation will never fit" apart
    from "the provider is having a bad minute". Such a caller still needs its
    own attempt ceiling: one trim is not guaranteed to be enough.
    """


# Phrasings different upstreams use for the same condition. Every one of these
# is about the INPUT being too big. A bare "token limit" would also match
# "max_tokens exceeds the model's maximum output token limit", which is a config
# bug, not a transcript-size one — and a caller that responds to this by
# trimming history would spin forever, since trimming cannot change max_tokens.
#
# Matching is deliberately narrow: a miss costs one wasted retry cycle and the
# RuntimeError we would have raised anyway, while a false positive kills a run
# that would have recovered. When in doubt, leave a phrase out.
_CONTEXT_LIMIT_PATTERNS = (
    "exceeded model token limit",   # the phrasing we actually hit
    "context length",
    "context window",
    "prompt is too long",
)


def _context_limit_message(err) -> str | None:
    """Return the provider's message if `err` is a context overflow, else None.

    The error body carries its own status code, but the code cannot decide this
    one: OpenRouter uses 400 both for a real context overflow AND as the wrapper
    for a transient upstream failure ("Provider returned error", code 400). So
    the code is useless here and the message is all there is to go on.
    """
    if isinstance(err, dict):
        msg = str(err.get("message") or "")
    else:
        msg = str(getattr(err, "message", None) or err or "")
    low = msg.lower()
    return msg if any(p in low for p in _CONTEXT_LIMIT_PATTERNS) else None


def _status_error_message(err: APIStatusError) -> str:
    """A one-line description of an HTTP error the SDK raised.

    Keeps the status code, which is the part that says what to do about it: 402
    means top up, 401 means the key, 404 means the model slug.
    """
    code = getattr(err, "status_code", None)
    return f"{type(err).__name__}{f' {code}' if code else ''}: {err}"


# added all level helpers for consistent design in case need later. 
_logger = logging.getLogger("llm")

def _info(msg: str) -> None:
    _logger.info("[llm] %s", msg)

def _debug(msg: str) -> None:
    _logger.debug("[llm] %s", msg)

def _warning(msg: str) -> None:
    _logger.warning("[llm] %s", msg)

@dataclass
class CostTracker:
    calls: list[dict] = field(default_factory=list)

    def record(self, response, model: str) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        extra = getattr(usage, "model_extra", {}) or {}
        cost = getattr(usage, "cost", None)
        if cost is None:
            cost = extra.get("cost")
        details = getattr(usage, "prompt_tokens_details", None)
        cached = 0
        if details is not None:
            cached = getattr(details, "cached_tokens", 0) or 0
            if not cached:
                cached = (getattr(details, "model_extra", {}) or {}).get("cached_tokens", 0) or 0
        if not cached:
            cached = (extra.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        self.calls.append({
            "model": model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "cached_prompt_tokens": int(cached),
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "cost_usd": float(cost or 0.0),
        })

    def summary(self) -> dict:
        per_model: dict[str, dict] = {}
        for c in self.calls:
            m = per_model.setdefault(
                c["model"],
                {"calls": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
            )
            m["calls"] += 1
            m["prompt_tokens"] += c["prompt_tokens"]
            m["cached_prompt_tokens"] += c.get("cached_prompt_tokens", 0)
            m["completion_tokens"] += c["completion_tokens"]
            m["cost_usd"] += c["cost_usd"]
        for m in per_model.values():
            m["cost_usd"] = round(m["cost_usd"], 6)
        return {
            "total_calls": len(self.calls),
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in self.calls),
            "total_cached_prompt_tokens": sum(c.get("cached_prompt_tokens", 0) for c in self.calls),
            "total_completion_tokens": sum(c["completion_tokens"] for c in self.calls),
            "total_cost_usd": round(sum(c["cost_usd"] for c in self.calls), 6),
            "per_model": per_model,
        }


def _empty_summary() -> dict:
    return {
        "total_calls": 0,
        "total_prompt_tokens": 0,
        "total_cached_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cost_usd": 0.0,
        "per_model": {},
    }


def merge_summaries(*summaries: dict) -> dict:
    """Sum N cost summaries (output of CostTracker.summary) into one."""
    out = _empty_summary()
    for s in summaries:
        if not s:
            continue
        out["total_calls"] += s.get("total_calls", 0) or 0
        out["total_prompt_tokens"] += s.get("total_prompt_tokens", 0) or 0
        out["total_cached_prompt_tokens"] += s.get("total_cached_prompt_tokens", 0) or 0
        out["total_completion_tokens"] += s.get("total_completion_tokens", 0) or 0
        out["total_cost_usd"] += float(s.get("total_cost_usd", 0.0) or 0.0)
        for model, m in (s.get("per_model") or {}).items():
            agg = out["per_model"].setdefault(
                model,
                {"calls": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
            )
            agg["calls"] += m.get("calls", 0) or 0
            agg["prompt_tokens"] += m.get("prompt_tokens", 0) or 0
            agg["cached_prompt_tokens"] += m.get("cached_prompt_tokens", 0) or 0
            agg["completion_tokens"] += m.get("completion_tokens", 0) or 0
            agg["cost_usd"] += float(m.get("cost_usd", 0.0) or 0.0)
    out["total_cost_usd"] = round(out["total_cost_usd"], 6)
    for m in out["per_model"].values():
        m["cost_usd"] = round(m["cost_usd"], 6)
    return out


def aggregate_cost(self_summary: dict, subagent_runs: list[dict]) -> dict:
    """Recursively roll up self-cost + all descendant subagent costs.

    `subagent_runs` is a list of {"output": {...}} entries as appended by
    StrongAgent / Explorer. For each child output we read its self-only cost
    from `out["cost_self"]` (NOT `out["cost"]`, which is already rolled up
    over the child's own descendants and would double-count). Recursion into
    `out["subagents"]` is the single summation path — every descendant
    contributes its `cost_self` exactly once, plus the root's `self_summary`
    arg.
    """
    summaries = [self_summary]
    for entry in subagent_runs or []:
        out = (entry or {}).get("output") or {}
        if "cost_self" not in out and (
            out.get("cost") or out.get("subagents") or out.get("success") is not None
        ):
            print(
                "warning: aggregate_cost: subagent output missing 'cost_self'; "
                "treating as zero. Likely a legacy run JSON.",
                file=sys.stderr,
            )
        child_self = out.get("cost_self") or _empty_summary()
        child_subs = out.get("subagents") or []
        summaries.append(aggregate_cost(child_self, child_subs))
    return merge_summaries(*summaries)


def make_client() -> OpenAI:
    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)


def chat(
    client: OpenAI,
    *,
    model: str,
    messages: list,
    tools: list | None = None,
    tool_choice: str = "auto",
    tracker: CostTracker | None = None,
):
    kwargs = {
        "model": model,
        "messages": messages,
        "extra_body": {"usage": {"include": True}},
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice

    last_err = None
    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            # The other door to the same condition: some providers return the
            # overflow as a real HTTP 400, which the SDK raises. Left alone it
            # propagates out of chat() as a BadRequestError — not a RuntimeError
            # — so the run-cleanup handlers in StrongAgent and Explorer miss it
            # and the run's output.json and costs.json are never written. Same
            # condition, same recovery, so it gets the same type.
            oversized = _context_limit_message(e)
            if oversized is not None:
                raise ContextLimitError(oversized) from e
            # A malformed request is terminal too. It must use the same
            # RuntimeError boundary as the other non-retryable HTTP statuses so
            # the run-cleanup handlers still persist output and costs.
            raise RuntimeError(_status_error_message(e)) from e
        except _RETRYABLE_EXCEPTIONS as e:
            last_err = f"{type(e).__name__}: {e}"
        except APIStatusError as e:
            # Any other HTTP error the SDK raises: 402 out of credit, 401 bad
            # key, 404 unknown model slug. Retrying cannot help — the next
            # attempt sends byte-identical bytes — but the type is what matters
            # here. StrongAgent and Explorer both end a run by catching
            # RuntimeError around chat(), and an APIStatusError is not one, so
            # it escaped both and took the process down with it: no output.json,
            # no costs.json, and the spend already incurred went unrecorded. A
            # 402 did exactly that three times in one test batch, once after 21
            # explorer iterations.
            #
            # MUST stay below the retryable clause: RateLimitError and
            # InternalServerError are APIStatusError subclasses, and matching
            # them here would make a rate limit fatal.
            #
            # A handful of unmapped statuses are transient rather than terminal
            # (see _RETRYABLE_STATUS_CODES) and rejoin the backoff instead.
            if getattr(e, "status_code", None) in _RETRYABLE_STATUS_CODES:
                last_err = f"{type(e).__name__}: {e}"
            else:
                raise RuntimeError(_status_error_message(e)) from e
        else:
            # Only the successful call is recorded — failed attempts carry no
            # usage, so cost isn't double-counted across retries.
            #
            # This runs BEFORE the choices check on purpose. An overflow
            # response was still billed, and recording it here is what puts that
            # spend in costs.json before ContextLimitError is raised. Moving it
            # below the check would look tidier and would silently drop it.
            if tracker is not None:
                tracker.record(response, model)
            if getattr(response, "choices", None):
                return response
            # OpenRouter surfaces upstream provider failures as a 200 with an
            # empty `choices` list and an `error` body. Most are transient.
            last_err = getattr(response, "error", None) or "no choices returned"
            # A context overflow is not. `kwargs` is built once above the loop,
            # so every retry sends byte-identical bytes and fails for the same
            # reason — the backoff only delays a certain failure and buries the
            # one detail the caller needs to recover from it.
            oversized = _context_limit_message(last_err)
            if oversized is not None:
                raise ContextLimitError(oversized)

        if attempt < LLM_MAX_RETRIES:
            delay = LLM_RETRY_BACKOFF_BASE * (2 ** attempt)
            _warning(
                f"{model} call failed ({progress.truncate(str(last_err), 100)}); retry {attempt + 1}/{LLM_MAX_RETRIES} in {delay}s",
            )
            time.sleep(delay)

    raise RuntimeError(
        f"LLM call to {model!r} failed after {LLM_MAX_RETRIES + 1} attempts: {last_err}"
    )
