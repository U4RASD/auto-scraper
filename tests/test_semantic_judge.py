"""The semantic judge's contract, and the one policy line that cost a real run.

The judge is the only gate between a working strategy and a confidence penalty:
a reject reaches ``update_strategy_card(slug, confidence_delta=CONFIDENCE_BUMP_FAILURE)``
in core/router.py, so a strategy that keeps being second-guessed stops being
picked. That makes a false reject expensive and mostly invisible — the run just
quietly escalates.

Two things are pinned here. The parse contract (what ``judge()`` does with a
well-formed, malformed, or missing tool call), and the prompt clause that says
the judge does not rule on whether a value is TRUE of the world. The second is
a prompt-text assertion, which is a weak test in general; it earns its place
because the failure it guards was observed, not hypothesised — a correctly
extracted publish date was rejected as "a future date".
"""
import json
import types

import pytest

from core import semantic_judge
from core.semantic_judge import JUDGE_TOOL, SYSTEM_PROMPT, judge


def _tool_call(name, args):
    return types.SimpleNamespace(
        id="c0",
        function=types.SimpleNamespace(
            name=name,
            arguments=args if isinstance(args, str) else json.dumps(args),
        ),
    )


def _response(tool_calls):
    msg = types.SimpleNamespace(content=None, tool_calls=tool_calls)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@pytest.fixture
def spy_chat(monkeypatch):
    """Replace chat() with a scripted stand-in; record the kwargs it was sent."""
    calls = []

    def make(response):
        def fake_chat(client, **kwargs):
            calls.append(kwargs)
            return response
        monkeypatch.setattr(semantic_judge, "chat", fake_chat)
        return calls

    return make


def _judge(**over):
    args = {"data": {"title": "A"}, "goal": "the title", "url": "http://x", "hints": None}
    args.update(over)
    return judge(object(), None, **args)


# ---- the parse contract -----------------------------------------------------

def test_an_accept_comes_back_with_its_reason(spy_chat):
    spy_chat(_response([_tool_call("judge", {"accept": True, "reason": "on goal"})]))
    assert _judge() == (True, "on goal")


def test_a_reject_comes_back_with_its_reason(spy_chat):
    spy_chat(_response([_tool_call("judge", {"accept": False, "reason": "captcha text"})]))
    assert _judge() == (False, "captcha text")


@pytest.mark.parametrize("response, expected", [
    (_response(None), "no tool call"),
    (_response([]), "no tool call"),
    (_response([_tool_call("something_else", {"accept": True, "reason": "r"})]), "unexpected tool"),
    (_response([_tool_call("judge", "{not json")]), "malformed judge args"),
])
def test_a_broken_verdict_fails_closed_with_a_diagnostic(spy_chat, response, expected):
    """No tool call, the wrong tool, or unparseable args all mean the judge did
    not answer. Returning accept=True there would trust junk, so each fails
    closed and says which one it was — the reason is logged by the caller."""
    spy_chat(response)
    accept, reason = _judge()
    assert accept is False
    assert expected in reason


def test_a_missing_accept_key_is_a_reject_not_a_crash(spy_chat):
    """`required` in the schema is not a guarantee the model honours it."""
    spy_chat(_response([_tool_call("judge", {"reason": "forgot the verdict"})]))
    assert _judge() == (False, "forgot the verdict")


# ---- what the judge is actually asked -------------------------------------

def test_the_verdict_is_forced_and_the_data_reaches_the_prompt(spy_chat):
    calls = spy_chat(_response([_tool_call("judge", {"accept": True, "reason": "ok"})]))
    _judge(data={"headline": "Rates rise"}, goal="the headline", url="http://x/a",
           hints="use .headline")

    kwargs = calls[0]
    assert kwargs["tools"] == JUDGE_TOOL
    assert kwargs["tool_choice"] == "required"   # a verdict, not an essay
    user = kwargs["messages"][1]["content"]
    assert "Rates rise" in user and "the headline" in user
    assert "http://x/a" in user and "use .headline" in user


def test_absent_hints_are_labelled_not_left_as_none(spy_chat):
    calls = spy_chat(_response([_tool_call("judge", {"accept": True, "reason": "ok"})]))
    _judge(hints=None)
    assert "Hints: (none)" in calls[0]["messages"][1]["content"]


# ---- the policy clause ------------------------------------------------------
#
# The prompt is hard-wrapped, so a clause that reads as one sentence is split by
# newlines in the source. Match against a whitespace-collapsed copy or these
# assertions break on a reflow that changed no words.

PROMPT = " ".join(SYSTEM_PROMPT.split())


def test_the_prompt_tells_the_judge_it_does_not_rule_on_the_world():
    """The observed failure: a correctly extracted publish date was rejected as
    "a future date". The judge has no clock and never sees the page, so that
    call was unverifiable — and it cost the strategy real confidence. This
    pins the clause that stops it, and the two facts it rests on.
    """
    assert "NOT your job: deciding whether a value is true of the world" in PROMPT
    assert "you do not know today's date" in PROMPT
    assert "You do NOT see the page" in PROMPT


def test_the_prompt_still_rejects_the_things_the_data_does_show():
    """The counterweight. Loosening the world-truth rule must not turn the judge
    into a rubber stamp: block pages and empty core content are visible IN the
    data and stay rejectable."""
    for clause in ("anti-bot block page", "garbled", "contradict the goal"):
        assert clause in PROMPT
    assert "Lean slightly toward rejection when the doubt is about the DATA" in PROMPT
