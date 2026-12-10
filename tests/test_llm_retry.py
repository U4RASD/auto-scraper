"""Tests for chat() retry-with-backoff on transient upstream failures."""
import types

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, BadRequestError, RateLimitError

from core import llm
from core.llm import CostTracker, chat


class _Resp:
    """Minimal stand-in for an OpenAI chat completion response."""

    def __init__(self, choices, error=None, usage=None):
        self.choices = choices
        self.error = error
        self.usage = usage


def _good(usage=None):
    return _Resp(choices=[types.SimpleNamespace(message="ok")], usage=usage)


def _no_choices():
    return _Resp(choices=[], error={"message": "Provider returned error", "code": 400})


class _Client:
    """Fake client; `create` walks a scripted list of responses/exceptions."""

    def __init__(self, scripted):
        self._scripted = scripted
        self.calls = 0
        outer = self

        class _Completions:
            def create(self, **kwargs):
                item = outer._scripted[outer.calls]
                outer.calls += 1
                if isinstance(item, Exception):
                    raise item
                return item

        self.chat = types.SimpleNamespace(completions=_Completions())


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Record sleep calls instead of actually sleeping."""
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    return sleeps


def test_retries_then_succeeds_on_no_choices(_no_sleep):
    client = _Client([_no_choices(), _no_choices(), _good()])
    resp = chat(client, model="m", messages=[])
    assert resp.choices  # the good response
    assert client.calls == 3
    assert len(_no_sleep) == 2  # slept before each of the 2 retries


def test_raises_after_exhausting_retries(_no_sleep):
    # LLM_MAX_RETRIES=3 -> 4 total attempts, all failing.
    client = _Client([_no_choices()] * 4)
    with pytest.raises(RuntimeError, match="failed after 4 attempts"):
        chat(client, model="m", messages=[])
    assert client.calls == 4
    assert len(_no_sleep) == 3


def test_retries_on_retryable_exception(_no_sleep):
    err = APITimeoutError(request=httpx.Request("POST", "http://x"))
    client = _Client([err, _good()])
    resp = chat(client, model="m", messages=[])
    assert resp.choices
    assert client.calls == 2
    assert len(_no_sleep) == 1


def test_non_retryable_exception_propagates_immediately(_no_sleep):
    client = _Client([ValueError("bad payload"), _good()])
    with pytest.raises(ValueError, match="bad payload"):
        chat(client, model="m", messages=[])
    assert client.calls == 1  # not retried
    assert len(_no_sleep) == 0


def test_tracker_records_only_successful_call(_no_sleep):
    usage = types.SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=5,
        prompt_tokens_details=None,
        model_extra={},
        cost=0.002,
    )
    tracker = CostTracker()
    client = _Client([_no_choices(), _good(usage=usage)])
    chat(client, model="m", messages=[], tracker=tracker)
    # the no-choices attempt carried no usage; only the success is recorded
    assert len(tracker.calls) == 1
    assert tracker.calls[0]["cost_usd"] == 0.002


# ---- context-limit: the one failure that must never be retried ---------------
#
# Observed case: the agent's messages grew past the
# model's window, and OpenRouter reported it as a 200 with empty `choices` and
# an error body carrying code 400 — the same code it uses for a transient
# "Provider returned error". chat() retried it three times and then raised a
# generic RuntimeError, so the caller could not tell "the provider is flaky"
# from "this conversation no longer fits and never will".


def _context_limit(message="Invalid request: Your request exceeded model token "
                           "limit: 262144 (requested: 295606)"):
    """The exact shape the failing run produced."""
    return _Resp(choices=[], error={"message": message, "code": 400})


def test_context_limit_is_not_retried(_no_sleep):
    client = _Client([_context_limit(), _good()])
    with pytest.raises(llm.ContextLimitError, match="exceeded model token limit"):
        chat(client, model="m", messages=[])
    assert client.calls == 1      # failed once, not four times
    assert len(_no_sleep) == 0    # and did not sleep to confirm it


def test_context_limit_error_is_a_runtime_error():
    """StrongAgent and Explorer catch RuntimeError around chat() to end the run
    cleanly and write output.json/costs.json. A separate hierarchy would escape
    both and lose the run."""
    assert issubclass(llm.ContextLimitError, RuntimeError)


def test_context_limit_carries_the_provider_message(_no_sleep):
    """The numbers are the recovery information — how far over, and by how much."""
    client = _Client([_context_limit()])
    with pytest.raises(llm.ContextLimitError) as exc:
        chat(client, model="m", messages=[])
    assert "262144" in str(exc.value) and "295606" in str(exc.value)


def test_bare_400_provider_error_is_still_retried(_no_sleep):
    """Regression guard for the classification. OpenRouter uses code 400 both
    for a context overflow and as the wrapper for a transient upstream failure,
    so the code cannot decide it — treating every 400 as permanent would kill
    runs that recover on their own."""
    client = _Client([_no_choices(), _no_choices(), _good()])
    assert chat(client, model="m", messages=[]).choices
    assert client.calls == 3


@pytest.mark.parametrize("message", [
    "This model's maximum context length is 8192 tokens. However, your messages resulted in 8500 tokens.",
    "prompt is too long: 250000 tokens > 200000 maximum",
    "Requested tokens exceed context window of 131072",
])
def test_other_upstream_phrasings_are_caught(_no_sleep, message):
    """Every provider words this differently and the wording drifts."""
    client = _Client([_context_limit(message), _good()])
    with pytest.raises(llm.ContextLimitError):
        chat(client, model="m", messages=[])
    assert client.calls == 1


def test_a_string_error_body_does_not_crash_the_check(_no_sleep):
    """`error` is not always a dict."""
    client = _Client([_Resp(choices=[], error="Provider returned error"), _good()])
    assert chat(client, model="m", messages=[]).choices
    assert client.calls == 2


def test_missing_error_body_is_still_retried(_no_sleep):
    """No `error` at all falls back to 'no choices returned', which says nothing
    about the request and so stays transient."""
    client = _Client([_Resp(choices=[], error=None), _good()])
    assert chat(client, model="m", messages=[]).choices
    assert client.calls == 2


# ---- the same overflow arriving as a raised BadRequestError -----------------
#
# Some providers return it as a genuine HTTP 400 rather than a 200-with-error.
# BadRequestError is not a RuntimeError, so left alone it escapes the handlers
# in StrongAgent and Explorer that end a run cleanly — the run would die without
# writing output.json or costs.json. Same condition, so it gets the same type.


def _bad_request(message):
    return BadRequestError(
        message,
        response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
        body=None,
    )


def test_a_raised_overflow_becomes_a_context_limit_error(_no_sleep):
    client = _Client([_bad_request("Your request exceeded model token limit: 262144"), _good()])
    with pytest.raises(llm.ContextLimitError):
        chat(client, model="m", messages=[])
    assert client.calls == 1
    assert len(_no_sleep) == 0


def test_a_raised_overflow_is_catchable_as_a_runtime_error(_no_sleep):
    """The property the run-cleanup handlers depend on: they catch RuntimeError,
    and a BadRequestError would sail straight past them."""
    client = _Client([_bad_request("prompt is too long: 250000 tokens > 200000 maximum")])
    with pytest.raises(RuntimeError):
        chat(client, model="m", messages=[])


def test_an_unrelated_bad_request_becomes_a_cleanup_safe_runtime_error(_no_sleep):
    """A malformed schema is terminal and must not bypass the run cleanup
    handlers, which catch RuntimeError rather than APIStatusError."""
    client = _Client([_bad_request("Invalid schema for tool 'fetch_url'"), _good()])
    with pytest.raises(RuntimeError, match="BadRequestError 400: Invalid schema"):
        chat(client, model="m", messages=[])
    assert client.calls == 1
    assert len(_no_sleep) == 0


def test_an_output_token_limit_is_not_a_context_limit(_no_sleep):
    """max_tokens too high is a config bug, not a transcript-size one. Calling it
    ContextLimitError would send a trim-and-retry caller into a loop, since
    trimming history cannot change max_tokens."""
    client = _Client([
        _Resp(choices=[], error={"message": "max_tokens exceeds the model's maximum output token limit", "code": 400}),
        _good(),
    ])
    assert chat(client, model="m", messages=[]).choices
    assert client.calls == 2      # retried, not raised as ContextLimitError


# ---- the catch-all for every other HTTP status ------------------------------
#
# The SDK only has named subclasses for 400/401/403/404/409/422/429/5xx; any
# other status arrives as a bare APIStatusError. That is not a RuntimeError, so
# it escaped the handlers in StrongAgent and Explorer and took the process down
# with it — no output.json, no costs.json, and the spend already incurred went
# unrecorded. The clause that fixes it sits BELOW the retryable one, and that
# ordering is what these two pin.


def _status_error(status, message):
    """A bare APIStatusError, the way the SDK raises one for an unmapped status."""
    return APIStatusError(
        message,
        response=httpx.Response(status, request=httpx.Request("POST", "http://x")),
        body=None,
    )


def _rate_limit(message):
    return RateLimitError(
        message,
        response=httpx.Response(429, request=httpx.Request("POST", "http://x")),
        body=None,
    )


def test_a_payment_required_ends_the_run_instead_of_crashing_it(_no_sleep):
    """402 out of credit. Retrying cannot help — the next attempt sends
    byte-identical bytes — so it is terminal, but terminal as a RuntimeError,
    which is the type the run-cleanup handlers actually catch. The status code
    survives into the message because it is the part that says what to do."""
    client = _Client([_status_error(402, "Insufficient credits"), _good()])
    with pytest.raises(RuntimeError, match="APIStatusError 402"):
        chat(client, model="m", messages=[])
    assert client.calls == 1       # not retried
    assert len(_no_sleep) == 0


def test_a_request_timeout_status_is_retried_not_treated_as_terminal(_no_sleep):
    """408 has no named SDK subclass, so it arrives as a bare APIStatusError and
    would otherwise be swept up as terminal alongside 402. But it describes a
    request that never landed — a proxy in front of the provider can emit one —
    and the next attempt has a real chance."""
    client = _Client([_status_error(408, "Request Timeout"), _good()])
    resp = chat(client, model="m", messages=[])
    assert resp.choices
    assert client.calls == 2
    assert len(_no_sleep) == 1


def test_a_rate_limit_is_still_retried_below_the_catch_all(_no_sleep):
    """The ordering invariant, and the reason it needs its own test.

    RateLimitError and InternalServerError are both APIStatusError subclasses.
    Hoisting the catch-all above the retryable clause would make every rate
    limit fatal — and every other test in this file would still pass. This is
    the one that fails.
    """
    client = _Client([_rate_limit("slow down"), _good()])
    resp = chat(client, model="m", messages=[])
    assert resp.choices
    assert client.calls == 2
    assert len(_no_sleep) == 1
