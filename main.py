"""AutoScraper CLI entrypoint.

Default flow:
    1. If saved strategies exist, ask the router (cheap moderate LLM) to pick
       candidates and try them in the sandbox.
    2. On router success, return.
    3. On router miss/failure, escalate to the strong agent with the trail.

Use --no-router to skip the cache-hit path and always use the strong agent.

Batch mode (--urls-file): the positional URL trains/picks a strategy as usual,
then the remaining URLs are run directly through the sandbox using that same
strategy — no more LLM calls. Failures are collected; at the end the user is
prompted to optionally escalate one failure to the strong agent, and the rest
are written to a file for later retry.
"""

import json
import logging
import sys
from pathlib import Path

import click

from core import memory_manager, validator
from core.agent import StrongAgent
from core.agent import _new_run_dir as _agent_new_run_dir
from core.explore_router import ExploreRouter
from core.explorer import Explorer
from core.llm import merge_summaries
from core.log_setup import configure_logging
from core.router import Router
from core.sandbox import run_code, run_strategy

_logger = logging.getLogger("autoscraper")


def _info(msg: str) -> None:
    _logger.info(msg)


def _warning(msg: str) -> None:
    _logger.warning(msg)


def _read_urls_file(path: str) -> list[str]:
    urls = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def _hints_dict(hints: str | None) -> dict | None:
    return {"text": hints} if hints else None


def _emit_final(payload: dict) -> None:
    """Persist payload to <run_dir>/output.json (if run_dir is known) and dump to stdout."""
    serialized = json.dumps(payload, indent=2, default=str)
    run_dir = payload.get("run_dir")
    if run_dir:
        out_path = Path(run_dir) / "output.json"
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(serialized, encoding="utf-8")
        except OSError as e:
            _warning(f"failed to persist {out_path}: {e}")
    click.echo(serialized)


def _finalize(
    payload: dict,
    summary: str = "",
    *,
    router: dict | None = None,
    agent: dict | None = None,
    explorer: dict | None = None,
) -> None:
    """Emit payload to stdout+disk, then echo summary (if any) and cost line to stderr."""
    _emit_final(payload)
    if summary:
        _info(summary)
    _info(_format_cost_line(router=router, agent=agent, explorer=explorer))


def _run_one_cached(
    slug: str,
    url: str,
    goal: str,
    hints: str | None,
    code: str | None = None,
) -> dict:
    """Run a saved strategy against a URL directly — no LLM calls.

    A strategy "passes" only when it returns status=ok AND non-empty data —
    mirroring Router._validate and ExploreRouter sample-validation so blank
    extractions aren't silently counted as successes.

    `code` overrides the on-disk strategy — used by --fresh runs, whose
    strategies exist only in memory.
    """
    if code is not None:
        sandbox_out = run_code(code, url, goal, _hints_dict(hints))
    else:
        sandbox_out = run_strategy(slug, url, goal, _hints_dict(hints))
    strategy_return = sandbox_out.get("result") or {}
    status_ok = (
        sandbox_out.get("status") == "ok"
        and isinstance(strategy_return, dict)
        and strategy_return.get("status") == "ok"
    )
    passed = status_ok and validator.has_meaningful_data(strategy_return.get("data"))
    if passed:
        reason = None
    elif status_ok:
        reason = strategy_return.get("reason") or "empty_data"
    else:
        reason = (
            (strategy_return.get("reason") if isinstance(strategy_return, dict) else None)
            or sandbox_out.get("status")
            or "unknown"
        )
    return {
        "url": url,
        "passed": passed,
        "data": strategy_return.get("data") if passed else None,
        "reason": reason,
    }


def _run_batch(
    slug: str,
    urls: list[str],
    goal: str,
    hints: str | None,
    code: str | None = None,
) -> list[dict]:
    """Run a saved strategy across many URLs, logging progress + status per URL to stderr."""
    results: list[dict] = []
    for i, u in enumerate(urls, start=1):
        _info(f"  [{i}/{len(urls)}] {u}")
        r = _run_one_cached(slug, u, goal, hints, code=code)
        results.append(r)
        status = "ok" if r["passed"] else f"failed: {r['reason']}"
        _info(f"      → {status}")
    return results


def _batch_summary(slug: str, results: list[dict]) -> dict:
    passed = sum(1 for r in results if r["passed"])
    return {
        "strategy": slug,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


def _format_router_failures(attempts: list[dict]) -> str:
    lines = []
    for a in attempts:
        diff = a.get("diff") or {}
        detail = (
            diff.get("judge_reason")
            or diff.get("detail")
            or diff.get("reason")
            or "unknown"
        )
        lines.append(f"  - {a['slug']}: {diff.get('reason', 'failed')} — {detail}")
    return "\n".join(lines)


def _run_extraction(
    *,
    url: str,
    goal: str,
    truth: dict | None,
    hints: str | None,
    no_router: bool,
    no_reasoning: bool,
    fresh: bool,
) -> tuple[dict, str | None, dict | None, dict | None, dict | None]:
    """Run router fast-path (when eligible) and escalate to StrongAgent on miss.

    Returns ``(first_payload, winning_slug, fresh_strategy, router_cost, agent_cost)``.
    """
    prior_attempts: list[dict] = []
    router_cost: dict | None = None
    agent_cost: dict | None = None
    winning_slug: str | None = None
    fresh_strategy: dict | None = None
    first_payload: dict | None = None

    if not no_router and not fresh and memory_manager.list_strategies():
        _info("→ Router: trying cached strategies...")
        router_out = Router(url=url, goal=goal, truth=truth, hints=hints).run()
        router_cost = router_out.get("cost")
        if router_out["success"]:
            winning_slug = router_out["strategy"]
            first_payload = {
                "via": "router",
                "url": url,
                "strategy": winning_slug,
                "data": router_out["data"],
                "cost": {"router": router_cost, "total_usd": router_cost["total_cost_usd"]},
            }
            _info(
                f"Router hit. Strategy: {winning_slug}. "
                f"Reason: {router_out.get('router_reason', '')}"
            )
        else:
            prior_attempts = router_out.get("attempts", [])
            if prior_attempts:
                _info(
                    f"→ Router tried {len(prior_attempts)} strategies, none passed. "
                    f"Escalating to strong agent.\n"
                    + _format_router_failures(prior_attempts)
                )
            else:
                _info(
                    f"→ Router no-match: {router_out.get('router_reason', '')}. "
                    f"Escalating to strong agent."
                )

    if winning_slug is None:
        agent = StrongAgent(
            url=url,
            goal=goal,
            truth=truth,
            hints=hints,
            prior_attempts=prior_attempts,
            no_reasoning=no_reasoning,
            fresh=fresh,
        )
        result = agent.run()
        agent_cost = result.get("cost")
        winning_slug = result.get("strategy") if result.get("success") else None
        if fresh and winning_slug:
            fresh_strategy = agent.fresh_strategies.get(winning_slug)
        total_usd = round(
            (router_cost["total_cost_usd"] if router_cost else 0)
            + (agent_cost["total_cost_usd"] if agent_cost else 0),
            6,
        )
        first_payload = {
            **result,
            "url": url,
            "cost": {"router": router_cost, "agent": agent_cost, "total_usd": total_usd},
            "run_dir": str(agent.run_dir),
        }

    assert first_payload is not None  # router-hit or agent branch above always assigns
    return first_payload, winning_slug, fresh_strategy, router_cost, agent_cost


def _run_explore(
    slug: str,
    seed_url: str,
    goal: str,
    hint: str | None,
    skip_cache: bool,
    run_dir: str | None,
    no_reasoning: bool = False,
    fresh: bool = False,
    extraction: dict | None = None,
) -> tuple[dict, dict | None]:
    """Returns (explore_result_dict, explorer_cost_summary_or_none).

    `extraction` overrides the on-disk strategy lookup — used by --fresh runs,
    whose strategies exist only in memory.
    """
    prior_explore_attempts: list[dict] = []
    explore_router_cost: dict | None = None
    if not skip_cache and not fresh:
        _info("→ ExploreRouter: trying cached explore strategy...")
        router_out = ExploreRouter(
            slug=slug, seed_url=seed_url, goal=goal, hints=hint
        ).run()
        if router_out.get("success"):
            # The exploring slug may differ from the extraction slug now that
            # the router borrows compatible strategies across slugs.
            explore_slug = router_out.get("explore_slug", slug)
            borrowed = (
                f" (via explore strategy '{explore_slug}')"
                if explore_slug != slug
                else ""
            )
            _info(
                f"ExploreRouter hit{borrowed}. {len(router_out['urls'])} URLs, "
                f"{len(router_out['sample_validated'])} sample-validated."
            )
            return router_out, router_out.get("cost")
        # Escalation context for the Explorer — symmetric with how Router
        # failures feed prior_attempts into StrongAgent.
        prior_explore_attempts = router_out.get("attempts") or []
        explore_router_cost = router_out.get("cost")
        _info(
            f"→ ExploreRouter miss: {router_out.get('reason')} "
            f"({len(prior_explore_attempts)} attempt(s) in trail). Escalating to Explorer."
        )

    if extraction is None:
        extraction = memory_manager.read_strategy(slug)
    run_dir_path = Path(run_dir) if run_dir else _agent_new_run_dir(seed_url)
    run_dir_path.mkdir(parents=True, exist_ok=True)
    explorer = Explorer(
        seed_url=seed_url,
        slug=slug,
        goal=goal,
        hint=hint,
        extraction_strategy=extraction,
        run_dir=run_dir_path,
        no_reasoning=no_reasoning,
        fresh=fresh,
        prior_explore_attempts=prior_explore_attempts,
    )
    out = explorer.run()
    # `out["cost"]` is the recursive rollup (self + any spawned subagents);
    # fall back to direct cost tracker only if the rollup is missing.
    explorer_cost = out.get("cost") or explorer.cost.summary()
    if explore_router_cost:
        # A router miss still spent money (Tier-0 judge calls, selector,
        # Tier-1 candidate validation). Fold it into the explore-stage cost —
        # same slot a router HIT already reports through (see early return above).
        explorer_cost = merge_summaries(explore_router_cost, explorer_cost or {})
    return out, explorer_cost


def _handle_explore_mode(
    *,
    first_payload: dict,
    winning_slug: str | None,
    fresh_strategy: dict | None,
    router_cost: dict | None,
    agent_cost: dict | None,
    url: str,
    goal: str,
    hints: str | None,
    explore: str,
    explore_max: int | None,
    no_explore_router: bool,
    no_reasoning: bool,
    fresh: bool,
) -> None:
    """Run explore discovery + batch extraction over discovered peer URLs."""
    if winning_slug is None:
        _finalize(
            first_payload,
            "Extraction did not produce a usable strategy — skipping explore.",
            router=router_cost,
            agent=agent_cost,
        )
        sys.exit(1)

    # Router-hit payloads carry no run_dir; allocate one so explore+batch
    # output is persisted to disk (mirrors the strong-agent path).
    if not first_payload.get("run_dir"):
        first_payload["run_dir"] = str(_agent_new_run_dir(url))

    explore_result, explorer_cost = _run_explore(
        slug=winning_slug,
        seed_url=url,
        goal=goal,
        hint=explore or None,
        skip_cache=no_explore_router,
        run_dir=first_payload.get("run_dir"),
        no_reasoning=no_reasoning,
        fresh=fresh,
        extraction=fresh_strategy,
    )
    first_payload["explore"] = explore_result
    if explorer_cost is not None:
        cost = first_payload.setdefault("cost", {})
        cost["explorer"] = explorer_cost
        prior_total = cost.get("total_usd") or 0
        cost["total_usd"] = round(prior_total + explorer_cost["total_cost_usd"], 6)

    if not explore_result.get("success"):
        _finalize(
            first_payload,
            f"Explore did not produce a URL list: "
            f"{explore_result.get('reason') or explore_result.get('summary')}",
            router=router_cost,
            agent=agent_cost,
            explorer=explorer_cost,
        )
        return

    all_urls = explore_result.get("urls") or []
    discovered = all_urls[:explore_max] if explore_max is not None else all_urls
    cap_note = (
        f" (capped to {explore_max} of {len(all_urls)})"
        if explore_max is not None and len(all_urls) > explore_max
        else ""
    )
    _info(
        f"→ Explore found {len(all_urls)} URL(s) via '{explore_result['via']}'{cap_note}. "
        f"Batch-extracting with strategy '{winning_slug}'."
    )
    batch_results = _run_batch(
        winning_slug,
        discovered,
        goal,
        hints,
        code=fresh_strategy["py"] if fresh_strategy else None,
    )
    summary = _batch_summary(winning_slug, batch_results)
    first_payload["batch"] = summary
    _finalize(
        first_payload,
        f"Explore+batch done: {summary['passed']}/{summary['total']} passed using '{winning_slug}'.",
        router=router_cost,
        agent=agent_cost,
        explorer=explorer_cost,
    )


def _handle_batch_mode(
    *,
    first_payload: dict,
    winning_slug: str | None,
    fresh_strategy: dict | None,
    router_cost: dict | None,
    agent_cost: dict | None,
    url: str,
    goal: str,
    hints: str | None,
    urls_file: str,
    no_reasoning: bool,
    fresh: bool,
) -> None:
    """Reuse the winning strategy across URLs from ``--urls-file``."""
    if winning_slug is None:
        _finalize(
            first_payload,
            "First URL did not produce a usable strategy — skipping batch.",
            router=router_cost,
            agent=agent_cost,
        )
        sys.exit(1)

    # Router-hit payloads carry no run_dir; allocate one so batch output persists.
    if not first_payload.get("run_dir"):
        first_payload["run_dir"] = str(_agent_new_run_dir(url))

    all_urls = _read_urls_file(urls_file)
    remaining = [u for u in all_urls if u != url]
    _info(
        f"→ Batch: reusing strategy '{winning_slug}' against {len(remaining)} more URL(s). "
        f"No further LLM calls."
    )

    batch_results = _run_batch(
        winning_slug,
        remaining,
        goal,
        hints,
        code=fresh_strategy["py"] if fresh_strategy else None,
    )
    summary = _batch_summary(winning_slug, batch_results)
    out_payload = {**first_payload, "batch": summary}
    _finalize(
        out_payload,
        f"Batch done: {summary['passed']}/{summary['total']} passed using strategy '{winning_slug}'.",
        router=router_cost,
        agent=agent_cost,
    )

    failures = [r for r in batch_results if not r["passed"]]
    if failures:
        _prompt_escalate(failures, urls_file, goal, hints, no_reasoning, fresh)


@click.command()
@click.argument("url")
@click.option("--goal", required=True, help="What to extract or find. Free text.")
@click.option(
    "--truth",
    "truth_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "Path to JSON file with expected output for validation against the "
        "positional URL only — not used for batch URLs or escalation."
    ),
)
@click.option("--hints", default=None, help="Optional free-text hints for the agent.")
@click.option(
    "--no-router",
    is_flag=True,
    help="Skip the cache-hit router; go straight to the strong agent.",
)
@click.option(
    "--urls-file",
    "urls_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "File of additional URLs (one per line). After URL is handled, the "
        "winning strategy is reused against these without further LLM calls."
    ),
)
@click.option(
    "--explore",
    "explore",
    is_flag=False,
    flag_value="",
    default=None,
    help=(
        "Find other same-domain pages of the same type as the seed URL and "
        "extract from them. Optional TEXT describes the target page type."
    ),
)
@click.option(
    "--explore-max",
    "explore_max",
    type=click.IntRange(min=0),
    default=None,
    help="Cap on how many discovered URLs are batch-extracted. Default: no cap (extract all).",
)
@click.option(
    "--no-explore-router",
    is_flag=True,
    help="Skip the explore cache; go straight to the Explorer strong agent.",
)
@click.option(
    "--no-reasoning",
    is_flag=True,
    help=(
        "Remove reasoning and subagent_considered fields from tool schemas — "
        "saves tokens, but also drops the spawn-vs-inline justification nudge."
    ),
)
@click.option("--verbose", is_flag=True, help="Show reasoning (DEBUG level output)")
@click.option("--silent", is_flag=True, help="Suppress all output except errors")
@click.option(
    "--fresh",
    is_flag=True,
    help=(
        "Debug: isolated run — persistent memory/strategies are neither read "
        "nor updated. Strategies saved during the run are kept in memory and "
        "reused for explore/batch within the run only."
    ),
)
def main(
    url: str,
    goal: str,
    truth_path: str | None,
    hints: str | None,
    no_router: bool,
    urls_file: str | None,
    explore: str | None,
    explore_max: int | None,
    no_explore_router: bool,
    no_reasoning: bool,
    verbose: bool,
    silent: bool,
    fresh: bool,
):
    configure_logging(verbose, silent)
    truth = (
        json.loads(Path(truth_path).read_text(encoding="utf-8"))
        if truth_path
        else None
    )

    if explore is not None and urls_file:
        click.echo("--explore is mutually exclusive with --urls-file.", err=True)
        sys.exit(2)

    first_payload, winning_slug, fresh_strategy, router_cost, agent_cost = _run_extraction(
        url=url,
        goal=goal,
        truth=truth,
        hints=hints,
        no_router=no_router,
        no_reasoning=no_reasoning,
        fresh=fresh,
    )

    if explore is not None:
        _handle_explore_mode(
            first_payload=first_payload,
            winning_slug=winning_slug,
            fresh_strategy=fresh_strategy,
            router_cost=router_cost,
            agent_cost=agent_cost,
            url=url,
            goal=goal,
            hints=hints,
            explore=explore,
            explore_max=explore_max,
            no_explore_router=no_explore_router,
            no_reasoning=no_reasoning,
            fresh=fresh,
        )
        return

    if not urls_file:
        summary_line = (
            f"Run dir: {first_payload['run_dir']}"
            if "run_dir" in first_payload
            else ""
        )
        _finalize(first_payload, summary_line, router=router_cost, agent=agent_cost)
        return

    _handle_batch_mode(
        first_payload=first_payload,
        winning_slug=winning_slug,
        fresh_strategy=fresh_strategy,
        router_cost=router_cost,
        agent_cost=agent_cost,
        url=url,
        goal=goal,
        hints=hints,
        urls_file=urls_file,
        no_reasoning=no_reasoning,
        fresh=fresh,
    )


def _prompt_escalate(
    failures: list[dict],
    urls_file: str,
    goal: str,
    hints: str | None,
    no_reasoning: bool = False,
    fresh: bool = False,
) -> None:
    click.echo("", err=True)
    click.echo(f"{len(failures)} URL(s) failed:", err=True)
    for i, f in enumerate(failures, start=1):
        click.echo(f"  [{i}] {f['url']} — {f['reason']}", err=True)

    if not sys.stdin.isatty():
        click.echo("\n(non-interactive stdin — skipping escalation prompt)", err=True)
        _write_remaining_file(
            [f["url"] for f in failures], urls_file, err_label="all failures"
        )
        return

    raw = click.prompt(
        "\nEscalate one to the strong agent? Enter index or press enter to skip",
        default="",
        show_default=False,
    ).strip()
    if not raw:
        _write_remaining_file(
            [f["url"] for f in failures], urls_file, err_label="all failures"
        )
        return

    try:
        idx = int(raw)
        if not 1 <= idx <= len(failures):
            raise ValueError
    except ValueError:
        click.echo(f"Invalid index '{raw}' — skipping.", err=True)
        _write_remaining_file(
            [f["url"] for f in failures], urls_file, err_label="all failures"
        )
        return

    chosen = failures[idx - 1]
    others = [f["url"] for j, f in enumerate(failures, start=1) if j != idx]

    remaining_path = _write_remaining_file(
        others, urls_file, err_label="remaining failures"
    )

    click.echo(
        f"\n→ Escalating {chosen['url']} to the strong agent. "
        f"This will build/update a strategy you can then re-run on the remaining failures.",
        err=True,
    )
    agent = StrongAgent(
        url=chosen["url"],
        goal=goal,
        hints=hints,
        no_reasoning=no_reasoning,
        fresh=fresh,
    )
    result = agent.run()
    esc_cost = result.get("cost")
    click.echo(json.dumps({"escalated": chosen["url"], **result}, indent=2, default=str))
    click.echo(f"\nRun dir: {agent.run_dir}", err=True)
    if esc_cost:
        click.echo(_format_cost_line(agent=esc_cost), err=True)
    if result.get("success") and result.get("strategy"):
        if fresh:
            click.echo(
                "\n(fresh run — the escalation strategy was kept in memory only, not persisted; "
                "re-run without --fresh to save a strategy you can retry the remaining failures with.)",
                err=True,
            )
        else:
            click.echo(
                f"\nTo retry the remaining failures with the new/updated strategy:\n"
                f"  python main.py <any-failed-url> --goal {goal!r}"
                f"{' --hints ' + repr(hints) if hints else ''}"
                f" --urls-file {remaining_path}",
                err=True,
            )


def _write_remaining_file(urls: list[str], urls_file: str, err_label: str) -> Path:
    out_path = Path(urls_file).with_suffix(Path(urls_file).suffix + ".remaining")
    out_path.write_text("\n".join(urls) + ("\n" if urls else ""), encoding="utf-8")
    click.echo(f"Wrote {len(urls)} {err_label} to {out_path}", err=True)
    return out_path


def _format_cost_line(
    router: dict | None = None,
    agent: dict | None = None,
    explorer: dict | None = None,
) -> str:
    def fmt(label: str, s: dict) -> str:
        prompt = s["total_prompt_tokens"]
        cached = s.get("total_cached_prompt_tokens", 0)
        pct = (
            f" [{cached}/{prompt} cached, {cached * 100 // prompt}%]"
            if prompt and cached
            else ""
        )
        return (
            f"{label}: ${s['total_cost_usd']:.4f} "
            f"({s['total_calls']} calls, {prompt}+{s['total_completion_tokens']} tok{pct})"
        )

    parts = []
    if router:
        parts.append(fmt("router", router))
    if agent:
        parts.append(fmt("agent", agent))
    if explorer:
        parts.append(fmt("explorer", explorer))
    costs = [c["total_cost_usd"] for c in (router, agent, explorer) if c]
    if costs:
        parts.append(f"TOTAL: ${sum(costs):.4f}")
    return "Cost — " + " | ".join(parts)


if __name__ == "__main__":
    main()
