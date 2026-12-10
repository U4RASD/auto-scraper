"""Compact string-formatting helpers for progress logging."""


def truncate(s: str, n: int = 120) -> str:
    """Collapse whitespace and truncate ``s`` to at most ``n`` characters."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"
