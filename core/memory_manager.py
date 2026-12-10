"""Lazy-loaded memory + strategy persistence.

Memory files in `memory/` use YAML frontmatter so callers can list
descriptions cheaply and only load full bodies on demand. Strategies live
in `strategies/<slug>.py` paired with a `.md` tool card.
"""
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import frontmatter

from config import (
    AGENT_MEMORY_DIR,
    MEMORY_DESCRIPTION_MAX_CHARS,
    MEMORY_STALE_AFTER_DAYS,
    STRATEGIES_DIR,
)

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class MemoryWrite(NamedTuple):
    """What a write produced: the file, and the exact stamp it recorded.

    `written` is returned rather than left for the caller to re-derive so an
    audit log can carry the SAME stamp the note carries. Two calls to
    datetime.now() either side of a file write can land on different
    seconds, and a join key that matches most of the time is worse than one
    that never does — it looks reliable until it quietly drops a row."""

    path: Path
    written: str


_WRITTEN_RE = re.compile(r"^written: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)$", re.M)

_STALE_CAVEAT = (
    "These notes are point-in-time observations of how the site behaved when "
    "they were written, not live state. Confirm a mechanism still works "
    "before building discover() on it."
)


def _one_line(value, limit: int | None = None) -> str:
    """Collapse whitespace so a value stays on one line. The index is one line
    per note, so a description with a newline in it would read as two.

    `limit` also caps the length. One line is not the same as one SHORT line,
    and the index is the one place where length compounds: every note's
    description is in every later run's system prompt, read or not. Truncation
    is marked with an ellipsis so a clipped description reads as clipped rather
    than as a sentence that happens to stop."""
    out = " ".join(str(value).split()) if value else ""
    if limit is not None and len(out) > limit:
        out = out[: max(0, limit - 1)].rstrip() + "…"
    return out


def _safe_name(value: str, kind: str = "name") -> str:
    """Reject values that could escape their directory when used as a filename.
    The model emits these, so they are not fully trusted — a value like
    ``../../foo`` must never reach a host filesystem path. An allowlist is used
    rather than a denylist of known-bad sequences: anything not explicitly
    permitted is rejected, which covers separators, traversal, null bytes and
    unicode lookalikes without enumerating them."""
    if not isinstance(value, str) or not _SLUG_RE.match(value):
        raise ValueError(
            f"invalid {kind} {value!r}: must match {_SLUG_RE.pattern} "
            "(lowercase letters/digits/_/-, no path separators)"
        )
    return value


def _safe_slug(slug: str) -> str:
    """Strategy-slug flavour of _safe_name; also guards collisions with the
    .explore.* naming."""
    return _safe_name(slug, "strategy slug")


def list_memories(directory: Path | None = None) -> list[dict]:
    """List memory notes in `directory`, defaulting to the agent's namespace so
    existing callers are unaffected; the Explorer passes EXPLORER_MEMORY_DIR.

    The default is resolved here rather than in the signature so the module
    global stays the single source of truth at call time — a default bound at
    def time would ignore anything that rebinds AGENT_MEMORY_DIR.

    A missing directory yields no items: Path.glob does not raise on one, so
    an agent whose namespace has no notes yet needs no placeholder file."""
    directory = AGENT_MEMORY_DIR if directory is None else directory
    items = []
    for p in sorted(directory.glob("*.md")):
        try:
            post = frontmatter.load(p)
        except Exception:
            # One unparseable note must not take the index down with it: the
            # index is built on every run, so a single bad file would stop the
            # agent before its first iteration. Memory is advisory; skip it.
            continue
        items.append({
            "name": post.get("name") or p.stem,
            "description": _one_line(post.get("description", ""), MEMORY_DESCRIPTION_MAX_CHARS),
            "load_when": post.get("load_when", []),
        })
    return items


def read_memory(name: str, directory: Path | None = None) -> str:
    directory = AGENT_MEMORY_DIR if directory is None else directory
    try:
        name = _safe_name(name, "memory name")
    except ValueError as e:
        # Reads answer the model in prose rather than raising, so a bad name
        # reads like a miss instead of derailing the run.
        return f"({e})"
    p = directory / f"{name}.md"
    if not p.exists():
        return f"(no memory file named '{name}')"
    return p.read_text(encoding="utf-8")


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _section(heading: str, body: str, written: str) -> str:
    """Render one note section. Both writers go through here so the two can
    never drift into two formats — _WRITTEN_RE has to match whatever either
    one produces, and a stamp it stops matching is a note that reads as
    ageless rather than as stale."""
    return f"\n## {' '.join(heading.split())}\nwritten: {written}\n\n{body}\n"


def _age_phrase(days: int) -> str:
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def render_memory_for_model(text: str, now: datetime | None = None) -> str:
    """Annotate each `written:` stamp with a readable age, and prepend the
    staleness caveat when nothing in the note is recent.

    Age comes from the stamp, not file mtime: mtime resets on a checkout or a
    container rebuild, and is per-file, so one fresh append would make every
    older note in the same file look current.

    Kept out of read_memory so the agent path is unchanged and this stays
    testable without a filesystem. Degrades rather than raises: text with no
    stamps passes through untouched, an unparseable stamp is left alone.
    """
    now = now or datetime.now(timezone.utc)
    ages: list[int] = []

    def annotate(m: re.Match) -> str:
        try:
            ts = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            return m.group(0)
        # Clamped: a future stamp means clock skew, not a note from tomorrow.
        days = max(0, (now - ts).days)
        ages.append(days)
        return f"{m.group(0)} ({_age_phrase(days)})"

    out = _WRITTEN_RE.sub(annotate, text)
    # min() is the NEWEST note: one recent append means the file is still
    # maintained, so the caveat would be misleading.
    if ages and min(ages) > MEMORY_STALE_AFTER_DAYS:
        out = f"{_STALE_CAVEAT}\n\n{out}"
    return out


def create_memory(
    name: str,
    description: str,
    load_when: list[str] | str | None,
    heading: str,
    body: str,
    directory: Path | None = None,
) -> MemoryWrite:
    """Create a memory note and write its first entry in one call.

    Frontmatter is authored by the caller, not filled in with a placeholder:
    `description` and `load_when` ARE the index entry a future run reads to
    decide whether to load this note, so a note created without them is
    written but unreachable.

    Raises FileExistsError rather than overwriting, so a mis-aimed create can
    never truncate notes accumulated across earlier runs.
    """
    directory = AGENT_MEMORY_DIR if directory is None else directory
    name = _safe_name(name, "memory name")
    p = directory / f"{name}.md"
    if p.exists():
        raise FileExistsError(
            f"memory note '{name}' already exists — "
            "use append_memory to add a note to it"
        )
    if isinstance(load_when, str):
        load_when = [load_when]
    # Built through the frontmatter serializer rather than an f-string: a
    # model-written description containing a reserved YAML character would
    # otherwise produce a file that raises on every later load.
    post = frontmatter.Post(
        "",
        name=name,
        description=_one_line(description, MEMORY_DESCRIPTION_MAX_CHARS),
        load_when=list(load_when or []),
    )
    # Frontmatter and first section go down in ONE write. Creating in two
    # steps meant a failure between them left a note with a description and no
    # body: it appears in the next run's index, promises something, and reads
    # as empty. The model has no way to tell that from a note whose subject
    # simply had nothing to say, and it cannot repair it either — create
    # refuses (the file exists) and the Explorer's append refuses (auto_create
    # is off for it).
    written = _now_stamp()
    directory.mkdir(parents=True, exist_ok=True)
    p.write_text(
        frontmatter.dumps(post).rstrip("\n") + "\n" + _section(heading, body, written),
        encoding="utf-8",
    )
    return MemoryWrite(p, written)


def append_memory(
    name: str,
    heading: str,
    body: str,
    directory: Path | None = None,
    auto_create: bool = True,
) -> MemoryWrite:
    """Append a `## heading` section stamped with the UTC time it was written.

    The `written:` line is injected here and never taken from the caller.

    `auto_create=True` preserves the extraction agent's long-standing
    behaviour. Callers whose notes need real frontmatter pass False, so a note
    is never born with a placeholder description that leaves it invisible in
    the next run's index.
    """
    directory = AGENT_MEMORY_DIR if directory is None else directory
    name = _safe_name(name, "memory name")
    p = directory / f"{name}.md"
    if not p.exists():
        if not auto_create:
            raise FileNotFoundError(
                f"no memory note named '{name}' — "
                "use create_memory to start one"
            )
        directory.mkdir(parents=True, exist_ok=True)
        p.write_text(f"---\nname: {name}\ndescription: (auto-created)\n---\n\n# {name}\n", encoding="utf-8")
    written = _now_stamp()
    with p.open("a", encoding="utf-8") as f:
        f.write(_section(heading, body, written))
    return MemoryWrite(p, written)


def list_strategies() -> list[dict]:
    items = []
    for md_path in sorted(STRATEGIES_DIR.glob("*.md")):
        if md_path.name.endswith(".explore.md"):
            continue
        py_path = md_path.with_suffix(".py")
        if not py_path.exists():
            continue
        try:
            post = frontmatter.load(md_path)
        except Exception:
            # One unparseable card must not take the whole index down: the
            # router builds this on every run, so a single bad file would
            # stop it before it could pick anything. Skip that strategy.
            continue
        items.append({
            "slug": md_path.stem,
            "site_type": post.get("site_type"),
            "goal": post.get("goal"),
            "validated_on": post.get("validated_on", []),
            "confidence": post.get("confidence"),
            "description": post.get("description", ""),
        })
    return items


def read_strategy(slug: str) -> dict:
    """Read a saved strategy. The slug is model-supplied and reaches a host
    path, so it goes through the same allowlist the save side uses; an
    invalid slug reads as a miss rather than raising, matching the
    not-found shape callers already handle."""
    try:
        slug = _safe_slug(slug)
    except ValueError:
        return {"py": None, "md": None}
    py = STRATEGIES_DIR / f"{slug}.py"
    md = STRATEGIES_DIR / f"{slug}.md"
    return {
        "py": py.read_text(encoding="utf-8") if py.exists() else None,
        "md": md.read_text(encoding="utf-8") if md.exists() else None,
    }


def _validate_card_frontmatter(md_card: str, label: str) -> None:
    """Ensure a strategy tool card has parseable YAML frontmatter."""
    try:
        frontmatter.loads(md_card)
    except Exception as e:
        raise ValueError(
            f"{label} md_card has invalid YAML frontmatter: {e}. "
            "Quote any values containing reserved YAML characters (| > : # & * ! % @ `)."
        )


def _update_card(
    md_path: Path,
    *,
    confidence_delta: float = 0.0,
    add_validated_domain: str | None = None,
) -> None:
    """Mutate a tool card's YAML frontmatter in place (confidence and validated_on)."""
    if not md_path.exists():
        return
    post = frontmatter.load(md_path)
    if confidence_delta:
        old = post.metadata.get("confidence")
        if old is None:
            old = 0.5
        new = max(0.0, min(1.0, float(old) + confidence_delta))
        post.metadata["confidence"] = round(new, 2)
    if add_validated_domain:
        existing = list(post.metadata.get("validated_on") or [])
        if add_validated_domain not in existing:
            existing.append(add_validated_domain)
            post.metadata["validated_on"] = existing
    md_path.write_text(frontmatter.dumps(post), encoding="utf-8")


def save_strategy(slug: str, py_code: str, md_card: str) -> Path:
    """Persist a strategy. Validates that md_card has parseable YAML frontmatter
    so the router never crashes loading it later. Raises ValueError on bad YAML.
    """
    slug = _safe_slug(slug)
    _validate_card_frontmatter(md_card, "strategy")
    py_path = STRATEGIES_DIR / f"{slug}.py"
    md_path = STRATEGIES_DIR / f"{slug}.md"
    py_path.write_text(py_code, encoding="utf-8")
    md_path.write_text(md_card, encoding="utf-8")
    return py_path


def update_strategy_card(
    slug: str,
    *,
    confidence_delta: float = 0.0,
    add_validated_domain: str | None = None,
) -> None:
    """Mutate the .md tool card's frontmatter in place. Used by the router to
    track per-use signal: bump confidence on success, knock it down on failure,
    and record newly-validated domains.
    """
    try:
        slug = _safe_slug(slug)
    except ValueError:
        return
    _update_card(
        STRATEGIES_DIR / f"{slug}.md",
        confidence_delta=confidence_delta,
        add_validated_domain=add_validated_domain,
    )


def _explore_py_path(slug: str) -> Path:
    return STRATEGIES_DIR / f"{slug}.explore.py"


def _explore_md_path(slug: str) -> Path:
    return STRATEGIES_DIR / f"{slug}.explore.md"


def has_explore_strategy(slug: str) -> bool:
    try:
        slug = _safe_slug(slug)
    except ValueError:
        return False
    return _explore_py_path(slug).exists() and _explore_md_path(slug).exists()


def read_explore_strategy(slug: str) -> dict:
    try:
        slug = _safe_slug(slug)
    except ValueError:
        return {"py": None, "md": None}
    py = _explore_py_path(slug)
    md = _explore_md_path(slug)
    return {
        "py": py.read_text(encoding="utf-8") if py.exists() else None,
        "md": md.read_text(encoding="utf-8") if md.exists() else None,
    }


def save_explore_strategy(slug: str, py_code: str, md_card: str) -> Path:
    """Persist an explore strategy. Validates YAML frontmatter."""
    slug = _safe_slug(slug)
    _validate_card_frontmatter(md_card, "explore")
    py_path = _explore_py_path(slug)
    md_path = _explore_md_path(slug)
    py_path.write_text(py_code, encoding="utf-8")
    md_path.write_text(md_card, encoding="utf-8")
    return py_path


def list_explore_strategies() -> list[dict]:
    items = []
    for md_path in sorted(STRATEGIES_DIR.glob("*.explore.md")):
        py_path = md_path.parent / (md_path.name[:-3] + ".py")
        if not py_path.exists():
            continue
        try:
            post = frontmatter.load(md_path)
        except Exception:
            continue
        slug = md_path.name[: -len(".explore.md")]
        items.append({
            "slug": slug,
            "site_type": post.get("site_type"),
            "target_page_type": post.get("target_page_type"),
            "method": post.get("method"),
            "validated_on": post.get("validated_on", []),
            "confidence": post.get("confidence"),
            "description": post.get("description", ""),
        })
    return items


def update_explore_card(
    slug: str,
    *,
    confidence_delta: float = 0.0,
    add_validated_domain: str | None = None,
) -> None:
    try:
        slug = _safe_slug(slug)
    except ValueError:
        return
    _update_card(
        _explore_md_path(slug),
        confidence_delta=confidence_delta,
        add_validated_domain=add_validated_domain,
    )
