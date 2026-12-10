"""Tests for discover-result-as-doc + finish reading URLs back by reference."""
from pathlib import Path
import pytest
from config import EXPLORER_DOCS_NS
from core import docs

# These docs belong to the Explorer, so they are written in its namespace.
NS = EXPLORER_DOCS_NS


def test_force_persists_small_result(tmp_path):
    urls = [f"https://x.com/{i}" for i in range(3)]
    env = docs.handle_doc("\n".join(urls), {"status": "ok"}, "discover_result", tmp_path, ns=NS, force=True)
    assert env["doc_id"] is not None  # small, but forced → persisted
    assert docs.read_doc_lines(tmp_path, env["category"], env["doc_id"]) == urls


def test_force_persists_large_result(tmp_path):
    urls = [f"https://x.com/{i}" for i in range(600)]
    env = docs.handle_doc("\n".join(urls), {"status": "ok"}, "discover_result", tmp_path, ns=NS, force=True)
    assert env["doc_id"] is not None
    assert docs.read_doc_lines(tmp_path, env["category"], env["doc_id"]) == urls


def test_non_forced_small_still_inlines(tmp_path):
    env = docs.handle_doc("tiny", {"k": 1}, "fetch_url", tmp_path, ns=NS)  # no force
    assert env["doc_id"] is None
    assert env["preview"] == "tiny"


def test_read_doc_lines_skips_blank_lines(tmp_path):
    env = docs.handle_doc("a\n\nb\n", {}, "discover_result", tmp_path, ns=NS, force=True)
    assert docs.read_doc_lines(tmp_path, env["category"], env["doc_id"]) == ["a", "b"]


def test_read_doc_lines_rejects_bad_ref(tmp_path):
    with pytest.raises(ValueError):
        docs.read_doc_lines(tmp_path, "explorer_docs_discover_result", "../../etc/passwd")


def test_is_doc_id_rejects_non_strings_without_raising(tmp_path):
    """The public shape check is what callers use to tell a malformed reference
    from a missing one, so it must answer for any value a model can emit."""
    assert docs.is_doc_id("deadbeefdeadbeef")
    assert docs.is_doc_id("explorer_docs_discover_result")
    assert not docs.is_doc_id("DEADBEEF")            # uppercase
    assert not docs.is_doc_id("../../etc/passwd")
    assert not docs.is_doc_id("")
    assert not docs.is_doc_id(None)
    for value in (12345, {"a": 1}, ["a"], True, 1.5):
        assert not docs.is_doc_id(value)             # answers, never raises


def test_read_doc_lines_unknown_id(tmp_path):
    (tmp_path / "docs").mkdir()
    with pytest.raises(ValueError):
        docs.read_doc_lines(tmp_path, "explorer_docs_discover_result", "deadbeef")


# ---- end-to-end: Explorer.run() drives discover -> finish(urls_doc_id) --------

import json
from types import SimpleNamespace
from unittest.mock import patch
from core.explorer import Explorer


def _tc(call_id, name, args_obj):
    return SimpleNamespace(id=call_id,
                           function=SimpleNamespace(name=name, arguments=json.dumps(args_obj)))


def _agent_msg(tool_calls):
    msg = SimpleNamespace(
        content="",
        tool_calls=tool_calls,
        model_dump=lambda exclude_none=False: {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        },
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_explorer(tmp_path):
    run_dir = tmp_path / "explorer_run"
    run_dir.mkdir(exist_ok=True)
    return Explorer(
        seed_url="https://x.com/seed", slug="s", goal="g", hint=None,
        extraction_strategy={"py": "", "md": ""}, run_dir=run_dir,
    )


def test_end_to_end_finish_by_docref(tmp_path):
    """discover() result is stored as a doc; finish references it by doc_id and
    the resolved URL list comes back in out['urls'] — the headline behavior."""
    found = ["https://x.com/a", "https://x.com/b", "https://x.com/c"]

    def fake_discover(code, seed_url, hints=None, path=None):
        return {"status": "ok", "result": {"status": "ok", "urls": found}, "logs": "", "exit_code": 0}

    explorer = _make_explorer(tmp_path)
    captured = {}

    def agent(*a, **k):
        # First call: run discover. Capture the doc_id it returns, then finish on it.
        if "did_discover" not in captured:
            captured["did_discover"] = True
            return _agent_msg([_tc("c1", "run_discover_code", {"code": "def discover(s,h=None): ...", "reasoning": "r"})])
        env = captured["discover_env"]
        return _agent_msg([_tc("c2", "finish", {
            "success": True, "summary": "done", "reasoning": "r",
            "urls_doc_id": env["doc_id"], "urls_doc_category": env["category"],
        })])

    # wrap the discover tool to capture its returned envelope (has the doc_id)
    orig = Explorer._tool_run_discover_code
    def spy(self, code):
        env = orig(self, code)
        captured["discover_env"] = env
        return env

    with patch("core.explorer.run_discover_code", side_effect=fake_discover), \
         patch.object(Explorer, "_tool_run_discover_code", spy), \
         patch("core.explorer.chat", side_effect=agent):
        out = explorer.run()

    assert out["success"] is True
    assert out["urls"] == found                    # resolved from the doc, not retyped
    assert (explorer.run_dir / "explore_output.json").exists()


def test_discover_error_reason_surfaced_in_envelope(tmp_path):
    """Regression for #1: a discover() that runs but fails must surface its inner
    status and reason (not be masked by the outer sandbox 'ok')."""
    def fake_discover(code, seed_url, hints=None, path=None):
        return {"status": "ok",
                "result": {"status": "error", "reason": "listing selector matched nothing"},
                "logs": "", "exit_code": 0}

    explorer = _make_explorer(tmp_path)
    with patch("core.explorer.run_discover_code", side_effect=fake_discover):
        env = explorer._tool_run_discover_code("def discover(s,h=None): ...")

    assert env["discover_status"] == "error"
    assert env["reason"] == "listing selector matched nothing"
    assert env["url_count"] == 0


# ---- the finish retry: a missing reference gets a turn, not a dead run -------
#
# The suite could not have caught the bug these cover. A run that loses 2,532
# discovered URLs and a run that genuinely found none produce the same
# explore_output.json, so asserting on the outcome alone passes either way.
# What follows asserts on the PATH: that the model is asked again, and that it
# is told which of the four things went wrong.

import logging

from config import MAX_FINISH_RETRIES


def _finish_args(**over):
    args = {"success": True, "summary": "done", "reasoning": "r"}
    args.update(over)
    return args


def _nudges(messages):
    """The finish-retry tool messages the model was handed, oldest first."""
    out = []
    for m in messages:
        if not (isinstance(m, dict) and m.get("role") == "tool"):
            continue
        try:
            body = json.loads(m.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        if body.get("error") == "not finished":
            out.append(body)
    return out


def _run_with_script(tmp_path, discover_result, finish_args_seq):
    """Drive Explorer.run(): one run_discover_code, then finish() once per entry
    in ``finish_args_seq``. Returns (out, nudges, explorer).

    Each finish entry may be a dict or a callable taking the captured discover
    envelope — the doc_id isn't known until discover has run.
    """
    def fake_discover(code, seed_url, hints=None, path=None):
        return {"status": "ok", "result": discover_result, "logs": "", "exit_code": 0}

    explorer = _make_explorer(tmp_path)
    captured = {"finishes": 0, "messages": []}

    def agent(*a, **k):
        captured["messages"] = k["messages"]
        if "discover_env" not in captured:
            return _agent_msg([_tc("c0", "run_discover_code",
                                   {"code": "def discover(s,h=None): ...", "reasoning": "r"})])
        i = captured["finishes"]
        captured["finishes"] += 1
        entry = finish_args_seq[min(i, len(finish_args_seq) - 1)]
        if callable(entry):
            entry = entry(captured["discover_env"])
        return _agent_msg([_tc(f"f{i}", "finish", entry)])

    orig = Explorer._tool_run_discover_code

    def spy(self, code):
        env = orig(self, code)
        captured["discover_env"] = env
        return env

    with patch("core.explorer.run_discover_code", side_effect=fake_discover), \
         patch.object(Explorer, "_tool_run_discover_code", spy), \
         patch("core.explorer.chat", side_effect=agent):
        out = explorer.run()

    return out, _nudges(captured["messages"]), explorer


def test_finish_without_a_doc_ref_is_asked_again_and_recovers(tmp_path):
    """The observed failure: the model called finish(success=True) and simply
    left out urls_doc_id, so a complete list was reported as zero URLs. It now
    gets a turn to supply the reference, and the run succeeds."""
    found = ["https://x.com/a", "https://x.com/b", "https://x.com/c"]
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": found},
        [
            _finish_args(),                                     # no urls_doc_id
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True
    assert out["urls"] == found          # the list survived the dropped parameter
    assert len(nudges) == 1
    assert "urls_doc_id" in nudges[0]["why"]
    assert "urls_doc_id" in nudges[0]["fix"]


def test_an_unresolvable_reference_reports_the_resolve_error(tmp_path):
    """A doc_id that doesn't resolve is a different problem from a missing one,
    and the model needs the resolver's own message to fix it."""
    found = ["https://x.com/a"]
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": found},
        [
            _finish_args(urls_doc_id="deadbeefdeadbeef"),
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True
    assert len(nudges) == 1
    assert "deadbeefdeadbeef" in nudges[0]["why"]
    assert "did not resolve" in nudges[0]["why"]
    assert "list_docs" in nudges[0]["fix"]


def test_a_reference_with_arguments_inside_it_is_named_as_malformed(tmp_path):
    """The observed failure this branch exists for: the model serialized the rest
    of the finish arguments into urls_doc_id, then repeated it verbatim when told
    only that it did not resolve. It needs to hear the shape is wrong, not that
    the doc is missing."""
    found = ["https://x.com/a"]
    stuffed = 'abc123", "urls_doc_category": "explorer_docs_discover_result'
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": found},
        [
            _finish_args(urls_doc_id=stuffed),
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True
    assert out["urls"] == found
    assert len(nudges) == 1
    assert "urls_doc_id" in nudges[0]["why"]
    assert "written inside it" in nudges[0]["why"]
    assert "did not resolve" not in nudges[0]["why"]   # not the sibling branch


def test_a_wrongly_shaped_id_is_not_blamed_on_embedded_arguments(tmp_path):
    """An id that is merely the wrong shape — uppercase here — carries no
    arguments. Telling it to take the other arguments out sends it to fix
    something that isn't there, and there are only MAX_FINISH_RETRIES turns."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": ["https://x.com/a"]},
        [
            _finish_args(urls_doc_id="DEADBEEFDEADBEEF"),
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True
    assert len(nudges) == 1
    assert "written inside it" not in nudges[0]["why"]
    assert "lowercase" in nudges[0]["why"]


def test_a_malformed_category_names_the_category_not_the_id(tmp_path):
    """Both fields are required now, so either can be the malformed one. Naming
    urls_doc_id when the category is what broke costs the model a retry."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": ["https://x.com/a"]},
        [
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category='not a category!'),
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True
    assert len(nudges) == 1
    assert "urls_doc_category" in nudges[0]["why"]
    assert nudges[0]["why"].startswith("urls_doc_category")


@pytest.mark.parametrize("bad", [12345, {"note": "none"}, ["a"], True])
def test_a_non_string_reference_is_an_error_not_a_crash(tmp_path, bad):
    """A model that puts a number or an object where the id goes must get a turn
    to fix it, not take the run down. The reference never reaches the filesystem,
    so this is a wrong argument like any other."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": ["https://x.com/a"]},
        [
            _finish_args(urls_doc_id=bad),
            lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                     urls_doc_category=env["category"]),
        ],
    )

    assert out["success"] is True                    # recovered, did not crash
    assert len(nudges) == 1
    assert "is not a doc id" in nudges[0]["why"]


def test_a_failed_finish_with_empty_references_does_not_resolve_anything(tmp_path):
    """success=False is told to pass "" for both references. That must stay a
    clean terminal failure — the schema requires the fields, so this path now
    runs on every honest give-up."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": ["https://x.com/a"]},
        [_finish_args(success=False, urls_doc_id="", urls_doc_category="")],
    )

    assert out["success"] is False
    assert out["urls"] == []
    assert nudges == []                              # an honest failure is not nudged


def test_an_empty_doc_is_named_as_empty_not_as_missing(tmp_path):
    """A discover that times out or finds nothing still leaves a result doc, so
    the model can point finish at one. Saying 'no urls_doc_id' there would send
    it looking for a parameter it did supply."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": []},
        [lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                  urls_doc_category=env["category"])],
    )

    assert out["success"] is False        # nothing to recover to; still terminates
    assert nudges, "an empty referenced doc should still earn a retry turn"
    assert "empty" in nudges[0]["why"]
    assert "urls_doc_id" not in nudges[0]["why"]


def test_urls_dropped_by_the_filter_are_reported_not_retried(caplog, tmp_path):
    """The one branch that is not the model's to fix. The URLs resolved and our
    own filter rejected them; filter_explore_urls counts a subdomain as a
    different host by design. A nudge here would ask the model to narrow
    discover until our rule is satisfied and then save that narrowed strategy,
    so this reports which rule dropped them and downgrades."""
    off_domain = ["https://other.com/a", "https://other.com/b"]
    with caplog.at_level(logging.WARNING):
        out, nudges, _ = _run_with_script(
            tmp_path,
            {"status": "ok", "urls": off_domain},
            [lambda env: _finish_args(urls_doc_id=env["doc_id"],
                                      urls_doc_category=env["category"])],
        )

    assert out["success"] is False
    assert nudges == []                   # reported, not retried

    warning = "\n".join(r.getMessage() for r in caplog.records
                        if r.levelno >= logging.WARNING)
    assert "explore filter" in warning
    assert "dropped_off_domain': 2" in warning   # which rule, and how many
    assert "did not resolve" not in warning
    assert "empty" not in warning


def test_a_model_that_never_supplies_a_reference_still_terminates(tmp_path):
    """The retry is bounded. A model that repeats the same bad call downgrades
    to failure instead of looping."""
    out, nudges, _ = _run_with_script(
        tmp_path,
        {"status": "ok", "urls": ["https://x.com/a"]},
        [_finish_args()],                 # every finish omits the reference
    )

    assert out["success"] is False
    assert out["urls"] == []
    assert len(nudges) == MAX_FINISH_RETRIES
