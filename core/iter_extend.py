"""Interactive max-iterations extender for top-level agent runs.

When a top-level run exhausts its iteration cap on an interactive TTY, ask the
user whether to grant more iterations rather than failing outright. Subagents
and non-interactive runs skip the prompt and fail-fast as before.
"""
import sys

from config import EXTEND_ITERATIONS_BATCH


def prompt_extend_iterations(
    label: str,
    iteration: int,
    attempt_n: int,
    last_assistant_text: str,
    last_saved: str | bool | None,
    cost_self: dict,
    cost_rolled: dict,
) -> int:
    """Show a peek of progress + cost and ask the user to extend the cap.

    Returns the number of extra iterations to grant (0 means stop). Returns 0
    immediately when stdin is not a TTY so non-interactive runs fail-fast.
    The user may answer ``y``/``yes`` (grants ``EXTEND_ITERATIONS_BATCH``),
    a positive integer (grants that many), or ``n``/empty (declines).
    """
    if not sys.stdin.isatty():
        return 0

    out = sys.stderr
    out.write(f"\n[{label}] hit max_iterations={iteration} without finishing.\n")
    if last_assistant_text:
        snippet = " ".join(last_assistant_text.split())[:300]
        out.write(f"  last reasoning: {snippet}\n")
    out.write(f"  attempts run: {attempt_n}\n")
    if last_saved:
        out.write(f"  last saved: {last_saved}\n")
    out.write(
        f"  cost so far: self=${cost_self.get('total_cost_usd', 0.0):.4f} "
        f"rolled=${cost_rolled.get('total_cost_usd', 0.0):.4f}\n"
    )
    out.write(f"Extend by {EXTEND_ITERATIONS_BATCH} more iterations? [y/N or number]: ")
    out.flush()
    try:
        answer = sys.stdin.readline().strip().lower()
    except Exception:
        return 0
    if not answer or answer in {"n", "no"}:
        return 0
    if answer in {"y", "yes"}:
        return EXTEND_ITERATIONS_BATCH
    try:
        n = int(answer)
    except ValueError:
        return 0
    return max(0, n)
