"""User-truth-based validation.

The user provides expected output for the example page; the validator does a
normalized field-by-field comparison. The strong agent reads the diff and
decides whether to accept, retry, or escalate.
"""
import re


def has_meaningful_data(value) -> bool:
    """True if ``value`` contains at least one non-empty leaf.

    Distinguishes a real extraction from a structurally-present but empty one.
    A strategy that returns ``{"status": "ok", "data": {...}}`` always yields a
    truthy ``data`` dict (it has keys), so ``bool(data)`` can't tell a full
    extraction from a blank one — e.g. ``{"title": "", "levels": {}}`` is junk
    but ``bool(...)`` is ``True``. This predicate looks at the leaves instead.

    Rules:
    - ``None`` / ``""`` (after strip) / empty dict / empty list -> not meaningful
    - numbers (including ``0``) and booleans (including ``False``) -> meaningful,
      since those are legitimate extracted values
    - dict / list / tuple -> meaningful iff ANY child is meaningful (recursive)

    Note: this is shape-agnostic. ``{"title": "X", "levels": {}}`` counts as
    meaningful because the title is non-empty — it cannot know that ``levels`` is
    the field the goal actually cares about. Catching goal-specific partial
    extractions needs the semantic judge, not this helper.
    """
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, dict):
        return any(has_meaningful_data(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_meaningful_data(v) for v in value)
    # Some other non-null object (rare) — treat its presence as meaningful.
    return True


def _normalize(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v).strip().lower()
    return v


def _eq(expected, got) -> bool:
    if isinstance(expected, dict) and isinstance(got, dict):
        return all(k in got and _eq(expected[k], got[k]) for k in expected)
    if isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return False
        return all(_eq(e, g) for e, g in zip(expected, got))
    # bool is a subclass of int, so True == 1 / False == 0 without this guard.
    # Treat booleans as distinct from numbers so truth values don't false-match.
    if isinstance(expected, bool) or isinstance(got, bool):
        return type(expected) is type(got) and expected == got
    return _normalize(expected) == _normalize(got)


def compare_to_truth(extracted: dict, truth: dict) -> dict:
    """Truth is the spec; extracted may have extras. Truth fields must all be
    present and equal (after whitespace/case normalization on strings).
    """
    matches, missing, wrong = [], [], []
    for k, expected in truth.items():
        if k not in extracted:
            missing.append(k)
            continue
        got = extracted[k]
        if _eq(expected, got):
            matches.append(k)
        else:
            wrong.append({"field": k, "expected": expected, "got": got})
    return {
        "match": not missing and not wrong,
        "matches": matches,
        "missing": missing,
        "wrong": wrong,
    }
