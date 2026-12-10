"""URL filtering helpers for explore output (pure, no I/O)."""
from urllib.parse import urlparse


def _strip_fragment(url: str) -> str:
    """Return url without trailing #fragment. Query string preserved."""
    idx = url.find("#")
    return url if idx < 0 else url[:idx]


def _seed_host(seed_url: str) -> str:
    """Hostname of the seed URL, lowercased. Robust to a scheme-less seed
    (e.g. ``example.com/x``): re-parse with a ``//`` prefix so the leading
    token is read as a netloc rather than a path. Returns "" only when no
    host can be recovered at all."""
    try:
        host = urlparse(seed_url).hostname
        if not host:
            host = urlparse("//" + seed_url.strip()).hostname
        return (host or "").lower()
    except Exception:
        return ""


def filter_explore_urls(urls: list[str], seed_url: str) -> tuple[list[str], dict]:
    """Filter a discover() URL list at the cache-replay boundary.

    Returns ``(filtered_urls, stats)``.

    Filtering rules (in order, per URL):

    - Drop URLs that fail :func:`urlparse` or have no hostname (``dropped_invalid``).
      Inputs are stripped of surrounding whitespace before any other check; an
      empty string after strip counts as ``dropped_invalid``.
    - Drop URLs whose hostname differs from ``seed_url``'s hostname,
      compared case-insensitively (``dropped_off_domain``). Subdomains
      count as different hosts: ``www.x.com`` and ``x.com`` do not
      match — this is intentional, since cross-subdomain links often
      lead to unrelated site sections. Port differences are ignored —
      ``x.com`` and ``x.com:8080`` count as same-domain (uses urlparse
      hostname, which strips port).
    - Drop the seed URL itself (``dropped_seed``). Comparison strips a
      trailing ``#fragment`` from both sides but does not strip query
      strings or normalize trailing slashes — different ``?id=`` values
      are distinct articles, and ``/foo`` vs ``/foo/`` are kept distinct
      to preserve exact-match semantics.
    - Deduplicate while preserving the order of first occurrence
      (``dropped_dup``).

    The helper is pure (no I/O) so callers can unit-test it trivially.

    ``stats`` always contains: ``input``, ``output``, ``dropped_dup``,
    ``dropped_seed``, ``dropped_off_domain``, ``dropped_invalid``.
    """
    stats = {
        "input": len(urls),
        "output": 0,
        "dropped_dup": 0,
        "dropped_seed": 0,
        "dropped_off_domain": 0,
        "dropped_invalid": 0,
    }

    seed_host = _seed_host(seed_url)
    seed_no_frag = _strip_fragment(seed_url)

    kept: list[str] = []
    seen: set[str] = set()
    for u in urls:
        if not isinstance(u, str) or not u:
            stats["dropped_invalid"] += 1
            continue
        u = u.strip()
        if not u:
            stats["dropped_invalid"] += 1
            continue
        try:
            p = urlparse(u)
        except Exception:
            stats["dropped_invalid"] += 1
            continue
        host = (p.hostname or "").lower()
        if not host:
            stats["dropped_invalid"] += 1
            continue
        if seed_host and host != seed_host:
            stats["dropped_off_domain"] += 1
            continue
        if _strip_fragment(u) == seed_no_frag:
            stats["dropped_seed"] += 1
            continue
        if u in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(u)
        kept.append(u)

    stats["output"] = len(kept)
    return kept, stats
