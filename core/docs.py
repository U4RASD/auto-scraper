"""Doc store: the single funnel for large tool results.

A "doc" is the bulky part of a tool result that is too big to keep inline in
the model's context (e.g. a 100KB HTML body). Managed tools split their result
into two parts and hand them to :func:`handle_doc`:

  - ``bulk``  — the large content, already serialized to text by the caller
                (an HTML string as-is; a URL list joined one-per-line). The
                funnel is format-agnostic: it only ever measures, previews, and
                writes text. It never inspects tool-specific shape.
  - ``meta``  — the small structured fields worth keeping inline (status,
                title, source, counts). Passed straight back through the
                envelope, never written to disk.

Return is a uniform envelope regardless of size, so callers never branch:

    {**meta, "doc_id", "preview", "line_count", "chunk_count", "byte_size",
     "category"}

  - Under threshold: ``doc_id`` is None, ``preview`` is the full bulk, nothing
    is persisted.
  - Over threshold: the bulk is written verbatim under the run dir and
    ``doc_id`` is set; ``preview`` is the first chunk.

Callers always inline the whole envelope.

Persistence layout (built for the model, not for debug):

    <run_dir>/docs/<category>/<doc_id>.txt

where ``category = "<ns>_<tool_name>"``. ``ns`` is the calling agent's doc
namespace (``explorer_docs`` for the Explorer, ``agent_docs`` for StrongAgent):
it is the folder level that keeps two agents' docs apart when they share a run
dir, and what :func:`list_docs` filters on so neither sees the other's. Build a
category with :func:`category_for` rather than writing the string out — a
hand-written literal is how a namespace rename leaves a stale reference behind.
Docs are write-once with a unique id;
there is no cache or invalidation — the same URL fetched twice yields two docs.

Security boundary: ids are generated here and a doc_id resolves to a fixed path
under the run dir via :func:`doc_path`. The model supplies a doc_id, never a
path — so a doc_id can never reach outside the docs tree. All read tools call
:func:`doc_path` rather than joining model input themselves.
"""
import logging
import re
import uuid
from pathlib import Path

from config import (
    DOC_CHUNK_CHARS,
    DOC_GREP_MAX_MATCHES,
    DOC_PREVIEW_CHARS,
    DOC_SIZE_THRESHOLD_CHARS,
    DOC_VIEW_MAX_CHUNKS,
    DOCS_DIRNAME,
)

_logger = logging.getLogger("docs")

# doc_ids we mint are hex uuids; the validator also accepts the "<ns>_<tool>"
# category segment. Both are matched against this to keep resolution on rails.
_ID_RE = re.compile(r"^[a-z0-9_]+\Z")


def is_doc_id(value: object) -> bool:
    """True if ``value`` has the shape of a plain id segment — what both a
    category and a doc_id must be.

    Public because callers outside this module need to tell a reference that is
    malformed from one that simply resolves to nothing, and the only other way
    to ask is to reach for the pattern itself, which couples them to a private
    name that can be renamed or tightened without them noticing.

    A non-string is False, never an exception. These values come from a model,
    and a number or an object arriving where an id belongs is a wrong reference
    to be reported back, not a crash to take the run down with.
    """
    return isinstance(value, str) and _ID_RE.match(value) is not None


def _docs_root(run_dir: Path) -> Path:
    return Path(run_dir) / DOCS_DIRNAME


def category_for(tool_name: str, ns: str) -> str:
    """Build a doc category: ``<ns>_<tool_name>``. The ONE place it is spelled out.

    Anything needing a category for a doc it did not itself create — a fallback
    when the model omits one, a test helper — calls this instead of writing the
    literal. A literal is exactly what survives a namespace rename and then
    resolves to a directory that no longer exists.

    Namespaces must never be prefixes of one another, or the :func:`list_docs`
    filter would leak one namespace into the other.
    """
    return f"{ns}_{tool_name}"


def _read_raw(path: Path) -> str:
    """Read a doc with NO newline translation.

    ``Path.read_text`` opens in universal-newlines mode, which rewrites \r\n and
    \r to \n — so a page served with CRLF would come back as something the site
    never sent, and the character offsets the read tools address by would not be
    the stored ones. Everything that reads a doc goes through here.
    """
    with path.open(encoding="utf-8", newline="") as f:
        return f.read()


def _write_raw(path: Path, text: str) -> None:
    """Write a doc verbatim. ``Path.write_text`` translates \n to os.linesep, so
    on Windows a page containing \r\n would be stored as \r\r\n — the doc would
    no longer be what was fetched.
    """
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(text)


def chunk_count(text: str) -> int:
    """How many chunks a doc of this text occupies (0 for empty).

    A chunk is ``DOC_CHUNK_CHARS`` characters; chunk k is characters
    [k*W, (k+1)*W). This is the doc's size in the unit the read tools address
    it by, so it travels in the envelope and in list_docs — the model knows
    whether a doc is worth paging or worth grepping before it reads any of it.
    """
    return -(-len(text) // DOC_CHUNK_CHARS)


def _chunk_span(start: int, end: int) -> tuple[int, int]:
    """Which chunk(s) the span [start, end) lands in, as (first, last).

    Both are plain ints so the caller can hand ``first`` straight to view_doc as
    an ``offset``. A long match can cross more than one boundary, so ``last`` is
    not necessarily ``first + 1``.
    """
    first = start // DOC_CHUNK_CHARS
    last = max(end - 1, start) // DOC_CHUNK_CHARS
    return first, last


def doc_path(run_dir: Path, category: str, doc_id: str) -> Path:
    """Resolve (category, doc_id) to the one fixed on-disk path, rejecting any
    value that isn't a plain id segment. This is the security boundary the read
    tools go through — never join model-supplied strings to a path directly.
    """
    if not is_doc_id(category) or not is_doc_id(doc_id):
        raise ValueError(f"invalid doc reference: category={category!r} doc_id={doc_id!r}")
    return _docs_root(run_dir) / category / f"{doc_id}.txt"


def handle_doc(bulk: str, meta: dict, tool_name: str, run_dir: Path, *, ns: str, force: bool = False) -> dict:
    """Funnel a tool result's bulk through the doc store; return an envelope.

    ``bulk`` must already be text (caller serializes lists/objects). ``meta`` is
    merged into the returned envelope and never persisted.

    ``ns`` is the calling agent's namespace (see :func:`category_for`). Keyword-
    only with no default on purpose: a default would let a caller who forgets it
    file into another agent's namespace, and a misfiled doc is invisible until
    someone reads the run dir by hand.

    Under the size threshold the bulk is returned inline with ``doc_id`` None and
    nothing is written — UNLESS ``force`` is set, in which case the bulk is always
    persisted and a ``doc_id`` is always returned. Use ``force`` when something
    must be referenceable by doc_id later regardless of size (e.g. a discover
    result that finish() reads back).
    """
    bulk = bulk if isinstance(bulk, str) else str(bulk)
    category = category_for(tool_name, ns)
    byte_size = len(bulk.encode("utf-8"))
    line_count = len(bulk.splitlines()) if bulk else 0
    chunks = chunk_count(bulk)

    envelope = dict(meta or {})

    if not force and len(bulk) <= DOC_SIZE_THRESHOLD_CHARS:
        envelope.update(
            doc_id=None,
            preview=bulk,
            line_count=line_count,
            chunk_count=chunks,
            byte_size=byte_size,
            category=category,
        )
        return envelope

    doc_id = uuid.uuid4().hex[:16]
    path = doc_path(run_dir, category, doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_raw(path, bulk)
    _logger.info("[docs] persisted %s/%s (%d bytes, %d lines)", category, doc_id, byte_size, line_count)

    envelope.update(
        doc_id=doc_id,
        preview=bulk[:DOC_PREVIEW_CHARS],
        line_count=line_count,
        chunk_count=chunks,
        byte_size=byte_size,
        category=category,
    )
    return envelope


# ----------------------------------------------------------------------------
# Read layer: list / view / grep over persisted docs.
#
# Content is addressed by CHUNK: a chunk is DOC_CHUNK_CHARS characters, so chunk
# k is characters [k*W, (k+1)*W) of the doc. Lines are not an address here — a
# minified page is one line, so a line offset can only ever name the whole
# document, which is exactly the context blowup the doc store exists to prevent.
# Chunks are an address and nothing more: view_doc returns the raw characters at
# that address with nothing inserted, truncated or marked, so windows stitch back
# together byte-for-byte and every part of a doc is reachable. That fidelity is
# load-bearing — the model writes discover() selectors and regexes against what
# it read, so altered text would produce code that misses the real page.
#
# A doc is referenced by (category, doc_id) — both come back in every envelope
# and every list_docs row, so the model always has them. Given the category we
# build the path directly via doc_path (no directory scan), and doc_path stays
# the single security boundary: a category or id that isn't a plain segment, or
# a pair that maps to no file, is rejected. Nothing here joins a model-supplied
# string onto a path directly.
# ----------------------------------------------------------------------------


def resolve_doc(run_dir: Path, category: str, doc_id: str) -> Path:
    """Return the on-disk path for (category, doc_id). Raises ValueError if the
    reference is not two plain segments or maps to no persisted doc."""
    path = doc_path(run_dir, category, doc_id)  # validates both segments
    if not path.is_file():
        raise ValueError(f"no doc with category={category!r} id={doc_id!r}")
    return path


def list_docs(run_dir: Path, *, ns: str) -> list[dict]:
    """Enumerate persisted docs: id, category, chunk_count, line_count, byte_size.

    Only docs in the caller's own namespace ``ns`` are listed. Two agents can
    share a run dir, and each should see only what it created — a doc_id from
    another agent's namespace is noise this one can do nothing useful with.

    Sorted by category then id for stable output. Returns [] when nothing has
    been persisted in this namespace this run.

    ``chunk_count`` is here as well as in the envelope on purpose: the envelope
    is a single message that scrolls out of context on a long run, and this is
    how the model re-finds a doc later — so it must be able to learn the doc's
    scale from a row here, without re-reading it.
    """
    root = _docs_root(run_dir)
    if not root.is_dir():
        return []
    prefix = f"{ns}_"
    items: list[dict] = []
    for cat_dir in sorted(root.iterdir()):
        if not cat_dir.is_dir() or not cat_dir.name.startswith(prefix):
            continue
        for f in sorted(cat_dir.glob("*.txt")):
            text = _read_raw(f)
            items.append({
                "doc_id": f.stem,
                "category": cat_dir.name,
                "chunk_count": chunk_count(text),
                "line_count": len(text.splitlines()) if text else 0,
                "byte_size": len(text.encode("utf-8")),
            })
    return items


def view_doc(run_dir: Path, category: str, doc_id: str, offset: int = 0, limit: int | None = None) -> dict:
    """Return a window of a doc: chunks [offset, offset+limit).

    ``offset`` and ``limit`` are in CHUNKS, not lines. Chunk k is characters
    [k*W, (k+1)*W) where W is ``DOC_CHUNK_CHARS``, so a window is bounded by
    construction — at most ``DOC_VIEW_MAX_CHUNKS`` chunks — no matter how the
    doc is laid out. This is what a line window could not do: a minified page is
    one line, so line offsets could only name the whole document.

    The returned ``text`` is the raw characters at that address, exactly as
    stored: nothing inserted, nothing truncated, nothing marked. Consecutive
    windows stitch back together with no gaps and no overlaps.

    ``offset`` is clamped to >= 0; ``limit`` defaults to and is capped at
    ``DOC_VIEW_MAX_CHUNKS``. Page by passing ``next_offset`` back as ``offset``;
    the doc's size in chunks is already known from the envelope and list_docs,
    so it is not repeated here.
    """
    path = resolve_doc(run_dir, category, doc_id)
    text = _read_raw(path)
    total = chunk_count(text)

    offset = max(0, int(offset))
    limit = DOC_VIEW_MAX_CHUNKS if limit is None else max(1, int(limit))
    limit = min(limit, DOC_VIEW_MAX_CHUNKS)

    end = min(offset + limit, total)
    window = text[offset * DOC_CHUNK_CHARS:end * DOC_CHUNK_CHARS] if end > offset else ""
    has_more = end < total
    return {
        "doc_id": doc_id,
        "offset": offset,
        "has_more": has_more,
        "next_offset": end if has_more else None,
        "text": window,
    }


def grep_doc(
    run_dir: Path,
    category: str,
    doc_id: str,
    pattern: str,
    skip: int = 0,
) -> dict:
    """Search one doc with a Python regex, returning the MATCHED TEXT of each hit
    and the chunk it lives in.

    Pure ``re`` over the doc's text — no subprocess, no shell. The pattern is
    only ever compiled as a regex and matched against file content; it can never
    become a command regardless of its content.

    What comes back per match is exactly what the pattern matched, plus ``chunk``
    — an int, so it can be passed straight to view_doc as ``offset``. A match that
    crosses a boundary also carries ``spans_to`` (the last chunk it reaches), so
    the caller knows to widen ``limit``. There is no context-size knob: returning
    only the
    match is what ``re`` does, and a model that wants surrounding text writes it
    into the pattern (``.{0,80}href="/en/[^"]*".{0,80}``). Whole lines are not an
    option — on a minified doc one line is the whole page.

    The scan always runs to the end of the doc, so ``total_matches`` is the true
    count, not the number returned. A capped result therefore tells the model how
    broad its pattern actually was, instead of only "at least this many".

    Paging: ``skip`` drops that many matches from the front, so the next call is
    ``skip = skip + returned``. The scan restarts from the top each time — a
    regex over a doc this size is trivial, and counting matches has no boundary
    to get wrong the way a resume position would.

    Compiled with ``re.MULTILINE``, so ``^`` and ``$`` anchor to every line
    rather than only to the start and end of the whole doc. Without it an
    anchored pattern returned at most one match on a doc holding one item per
    line, which is the shape the docs the model most often greps actually have:
    a sitemap doc's ``^url\\t`` idiom (documented in fetch_sitemap's own tool
    description) matched once on a 115,052-line doc, and a discover_result doc
    of one URL per line could not be checked family-by-family before finish.

    NOT ``re.DOTALL``. That would let a single ``.*`` run across the whole doc
    and return one enormous match, which is the opposite of what the chunked
    read layer is for.

    ``$`` matches before a bare ``\\n``, never before ``\\r\\n``, so anchoring
    to end-of-line on a CRLF doc needs ``\\r?$``. Sitemap and discover_result
    are LF-joined, but fetched pages are stored exactly as served and several
    sites serve CRLF.

    On an invalid regex, returns an ``error`` rather than raising, so a bad
    pattern from the model is a recoverable tool result.
    """
    path = resolve_doc(run_dir, category, doc_id)
    if not isinstance(pattern, str) or pattern == "":
        return {"doc_id": doc_id, "error": "empty pattern"}
    try:
        rx = re.compile(pattern, re.MULTILINE)
    except re.error as e:
        return {"doc_id": doc_id, "error": f"invalid regex: {e}"}

    text = _read_raw(path)
    skip = max(0, int(skip))

    matches: list[dict] = []
    total_matches = 0
    for m in rx.finditer(text):
        total_matches += 1
        if total_matches <= skip or len(matches) >= DOC_GREP_MAX_MATCHES:
            continue  # keep scanning: total_matches must be the true count
        first, last = _chunk_span(m.start(), m.end())
        hit = {"text": m.group(0), "chunk": first}
        if last != first:
            hit["spans_to"] = last
        matches.append(hit)

    return {
        "doc_id": doc_id,
        "pattern": pattern,
        "skip": skip,
        "returned": len(matches),
        "total_matches": total_matches,
        "has_more": skip + len(matches) < total_matches,
        "matches": matches,
    }


def read_doc_text(run_dir: Path, category: str, doc_id: str) -> str:
    """Return a doc's full text, unchanged.

    For reading back a stored result whose content is ONE value rather than a
    list of them — e.g. the JSON a run_code attempt returned, which finish()
    resolves so the model never has to retype an extraction. Use
    :func:`read_doc_lines` when the doc is a list, one item per line.

    Raises ValueError if the reference doesn't resolve — same security boundary
    as the read tools.
    """
    return _read_raw(resolve_doc(run_dir, category, doc_id))


def read_doc_lines(run_dir: Path, category: str, doc_id: str) -> list[str]:
    """Return a doc's non-empty lines. Used to read back a stored list (e.g. the
    URL list in a discover result doc) by (category, doc_id). Raises ValueError
    if the reference doesn't resolve — same security boundary as the read tools.
    """
    path = resolve_doc(run_dir, category, doc_id)
    return [ln for ln in _read_raw(path).splitlines() if ln.strip()]
