"""Moderate-LLM semantic check: does extracted data plausibly satisfy the goal?

Shared by:
  - Router — validating a cached strategy's output on the seed URL.
  - ExploreRouter — validating sample URLs before trusting a whole batch.

`has_meaningful_data` (in core.validator) catches structurally-blank
extractions cheaply with no LLM call. This judge catches the harder cases it
can't: goal-specific partial extractions (e.g. a title was found but the
per-level body the goal asked for is empty), anti-bot block pages, and values
that contradict the goal.

It judges the DATA, never the world. It never sees the page and has no clock,
so it cannot confirm that a value is true — only that it is well-formed, on
goal, and not boilerplate. A false reject is not free: Router penalises the
strategy's confidence (CONFIDENCE_BUMP_FAILURE) and escalates, so a working
strategy that keeps being second-guessed on unverifiable grounds eventually
stops being picked.
"""
import json

from config import MODERATE_MODEL
from core.llm import chat

SYSTEM_PROMPT = """\
You are AutoScraper's semantic check. A saved strategy was just run against a
new URL; judge whether the extracted data plausibly satisfies the user's goal.

You are given the goal, the URL, any hints, and the extracted data. You do NOT
see the page, and you do not know today's date. Judge what the data itself
shows you.

Accept if: the shape is reasonable, the fields the goal asked for are
populated, no obvious wrongness (empty/placeholder strings, error-page
boilerplate, CAPTCHA text, fields that contradict the goal).

Reject if: data is clearly the wrong type for the goal, looks like an anti-bot
block page, fields are missing/garbled, the core content the goal asks for is
empty even though other fields are populated, or values directly contradict the
goal.

NOT your job: deciding whether a value is true of the world. Whether a date is
in the future, whether a price is right, whether a name is real, whether a
number is too large — you cannot check any of it, and the extractor's job is to
report what the page says, not to be correct about reality. A well-formed value
is not wrong because it surprises you. This has cost a real run: a correctly
extracted publish date was rejected as "a future date", and a working strategy
lost confidence for it.

Lean slightly toward rejection when the doubt is about the DATA in front of you
— a field that looks garbled, half-empty, or off-goal. When the doubt is about
something you have no way to check, that is not a reason to reject. And don't
reject plausible data just because you can't be 100% sure; the user can re-run
with a truth fixture if they need stronger guarantees.

Call judge() exactly once.
"""

JUDGE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "judge",
            "description": "Your verdict on whether extracted data satisfies the goal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "accept": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["accept", "reason"],
            },
        },
    }
]


def judge(client, tracker, *, data, goal: str, url: str, hints: str | None) -> tuple[bool, str]:
    """Returns (accept, reason). On any judge failure (no tool call, malformed
    args), returns accept=False with a diagnostic reason so the caller moves on
    rather than trusting junk.
    """
    user_msg = (
        f"Goal: {goal}\n"
        f"URL: {url}\n"
        f"Hints: {hints or '(none)'}\n\n"
        f"Extracted data:\n{json.dumps(data, indent=2, default=str, ensure_ascii=False)[:10000]}"
    )
    response = chat(
        client,
        model=MODERATE_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        tools=JUDGE_TOOL,
        tool_choice="required",
        tracker=tracker,
    )
    msg = response.choices[0].message
    if not msg.tool_calls:
        return False, "semantic check: no tool call returned"
    tc = msg.tool_calls[0]
    if tc.function.name != "judge":
        return False, f"semantic check: unexpected tool {tc.function.name}"
    try:
        args = json.loads(tc.function.arguments or "{}")
    except json.JSONDecodeError:
        return False, "semantic check: malformed judge args"
    return bool(args.get("accept")), str(args.get("reason", ""))
