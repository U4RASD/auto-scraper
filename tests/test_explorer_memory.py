"""Explorer memory: index, tools, gates, audit log.

Several tests assert on prompt and tool-description wording. That is
deliberate. Those sentences ARE the design — they are the only thing telling
the model that memory may add somewhere to look and never justify skipping
one. A refactor can delete them without breaking any behaviour, and nothing
else would notice.
"""
import json
import re

import pytest

from core import explorer as explorer_mod
from core import memory_manager as mm
from core.explorer import _BASE_TOOLS, Explorer

STAMP_RE = re.compile(r"^written: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)$", re.M)


@pytest.fixture
def mem(tmp_path, monkeypatch):
    """Redirect explorer writes to a tmpdir. Not created up front: the code
    must make it at point of use."""
    d = tmp_path / "memory" / "explorer"
    monkeypatch.setattr(explorer_mod, "EXPLORER_MEMORY_DIR", d)
    monkeypatch.setattr(explorer_mod, "MEMORY_DIR", tmp_path / "memory")
    return d


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(explorer_mod, "make_client", lambda *a, **k: None)
    counter = {"n": 0}

    def _make(**kw):
        counter["n"] += 1
        run_dir = tmp_path / f"run{counter['n']}"
        run_dir.mkdir()
        return Explorer(
            seed_url="https://news.example.com/en/articles/pages/1",
            slug="ex", goal="title", hint=None,
            extraction_strategy={"py": "code", "md": "card"},
            run_dir=run_dir, **kw,
        )
    return _make


def _tool(name):
    return next(t["function"] for t in _BASE_TOOLS if t["function"]["name"] == name)


def _seed(mem, name="example_news"):
    return mm.create_memory(
        name, "Access and enumeration", ["example.com", "drupal"],
        "Pagination via ?page=N", "Keeps returning results past the pager.", mem,
    )


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

def test_index_is_empty_before_anything_is_written(mem, make):
    assert "(no memory notes yet)" in make()._build_messages()[0]["content"]


def test_index_lists_notes_but_never_their_bodies(mem, make):
    _seed(mem)
    system = make()._build_messages()[0]["content"]
    assert "- example_news: Access and enumeration" in system
    assert "example.com" in system
    assert "Keeps returning results past the pager." not in system


def test_index_is_one_line_per_note(mem, make):
    mm.create_memory("a", "first\nsecond", [], "h", "b", mem)
    mm.create_memory("b", "other", [], "h", "b", mem)
    block = make()._build_messages()[0]["content"].split("Memory index")[1]
    lines = [l for l in block.strip().splitlines()[1:] if l.strip()]
    assert len([l for l in lines if l.startswith("- ")]) == 2
    assert all(l.startswith("- ") for l in lines)


def test_a_long_description_cannot_dominate_the_index(mem, make):
    """The description is the one field a single run imposes on every later
    one: it is in the system prompt whether or not the note is opened, and the
    model writes it after reading a page we do not control. Capped on write."""
    mm.create_memory("wordy", "D" * 5_000, [], "h", "b", mem)
    line = [l for l in make()._build_messages()[0]["content"].splitlines()
            if l.startswith("- wordy:")][0]
    assert len(line) < 300
    # reads as clipped, not as a sentence that happens to stop
    assert "…" in line and "D…" in line


def test_the_cap_also_applies_on_read(mem):
    """A note written before the cap, or edited by hand, must not get a free
    pass — the index is rebuilt from disk on every run, so read is the backstop."""
    mem.mkdir(parents=True)
    (mem / "old.md").write_text(
        "---\nname: old\ndescription: " + "D" * 5_000 + "\n---\n\n# old\n",
        encoding="utf-8",
    )
    assert len(mm.list_memories(mem)[0]["description"]) <= 200


def test_a_normal_description_is_untouched(mem):
    """The cap must be invisible to every real note — one clipped description
    is a worse index entry than none, so the bar has to sit above real use."""
    desc = "Access and enumeration notes for example.com article pages."
    mm.create_memory("ex_news", desc, [], "h", "b", mem)
    assert mm.list_memories(mem)[0]["description"] == desc


def test_a_corrupt_note_does_not_stop_the_run(mem, make):
    _seed(mem)
    (mem / "broken.md").write_text("---\nname: b\ndescription: [x\n---\n", encoding="utf-8")
    assert "- example_news:" in make()._build_messages()[0]["content"]


# --------------------------------------------------------------------------
# read_memory
# --------------------------------------------------------------------------

def test_read_returns_the_body_with_ages(mem, make):
    _seed(mem)
    body = make()._dispatch("read_memory", {"name": "example_news"})["body"]
    assert "Keeps returning results past the pager." in body
    assert "(today)" in body


def test_read_miss_and_bad_name_come_back_as_text(mem, make):
    _seed(mem)
    x = make()
    assert "(no memory file" in x._dispatch("read_memory", {"name": "absent"})["body"]
    assert "invalid memory name" in x._dispatch("read_memory", {"name": "../../x"})["body"]


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------

def test_create_then_append_then_next_run_sees_it(mem, make):
    x = make()
    assert x._dispatch("create_memory", {
        "name": "example_news", "description": "Access and enumeration",
        "load_when": ["example.com"], "heading": "Pager", "body": "?page=N works.",
    }) == {"saved": "example_news", "created": True}
    assert x._dispatch("append_memory", {
        "name": "example_news", "heading": "Ajax", "body": "POST views/ajax.",
    }) == {"saved": "example_news", "created": False}

    system = make()._build_messages()[0]["content"]
    assert "- example_news: Access and enumeration" in system
    body = make()._dispatch("read_memory", {"name": "example_news"})["body"]
    assert "?page=N works." in body and "POST views/ajax." in body


def test_write_errors_are_tool_results_naming_the_other_tool(mem, make):
    _seed(mem)
    x = make()
    r = x._dispatch("create_memory", {"name": "example_news", "description": "d",
                                      "load_when": [], "heading": "h", "body": "b"})
    assert "append_memory" in r["error"]
    r = x._dispatch("append_memory", {"name": "ghost", "heading": "h", "body": "b"})
    assert "create_memory" in r["error"]
    r = x._dispatch("create_memory", {"name": "../../x", "description": "d",
                                      "load_when": [], "heading": "h", "body": "b"})
    assert "invalid memory name" in r["error"]


def test_a_failed_write_leaves_the_note_untouched(mem, make):
    _seed(mem)
    before = mm.read_memory("example_news", mem)
    make()._dispatch("create_memory", {"name": "example_news", "description": "clobber",
                                       "load_when": [], "heading": "h", "body": "b"})
    assert mm.read_memory("example_news", mem) == before


# --------------------------------------------------------------------------
# Audit log
# --------------------------------------------------------------------------

def test_audit_log_joins_to_the_note_by_stamp(mem, make):
    """The whole point of the log. If the two sides read the clock separately
    they can land on different seconds and the join drops rows silently."""
    x = make()
    x._dispatch("create_memory", {"name": "n", "description": "d", "load_when": [],
                                  "heading": "h1", "body": "b1"})
    x._dispatch("append_memory", {"name": "n", "heading": "h2", "body": "b2"})
    log = json.loads((x.run_dir / "memory_writes.json").read_text(encoding="utf-8"))
    assert [e["ts"] for e in log] == STAMP_RE.findall(mm.read_memory("n", mem))
    assert [e["op"] for e in log] == ["create", "append"]


def test_audit_log_path_is_relative_to_the_memory_root(mem, make):
    """So entries stay unambiguous if the agent ever logs to the same file."""
    x = make()
    x._dispatch("create_memory", {"name": "n", "description": "d", "load_when": [],
                                  "heading": "h", "body": "b"})
    log = json.loads((x.run_dir / "memory_writes.json").read_text(encoding="utf-8"))
    assert log[0]["file"] == "explorer/n.md"


def test_a_broken_audit_log_does_not_fail_the_write(mem, make):
    """Best effort: the note is the product, the log is bookkeeping."""
    x = make()
    (x.run_dir / "memory_writes.json").mkdir()  # unwritable as a file
    r = x._dispatch("create_memory", {"name": "n", "description": "d", "load_when": [],
                                      "heading": "h", "body": "b"})
    assert r == {"saved": "n", "created": True}
    assert "b" in mm.read_memory("n", mem)


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------

def test_fresh_mode_disables_index_read_and_write(mem, make):
    _seed(mem)
    x = make(fresh=True)
    assert "(no memory notes yet)" in x._build_messages()[0]["content"]
    assert x._dispatch("read_memory", {"name": "example_news"})["body"] is None
    r = x._dispatch("create_memory", {"name": "new", "description": "d",
                                      "load_when": [], "heading": "h", "body": "b"})
    assert r["saved"] is None and "fresh mode" in r["note"]
    assert not (mem / "new.md").exists()
    assert not (x.run_dir / "memory_writes.json").exists()


def test_subagents_read_but_do_not_write(mem, make):
    """A nested explorer sees one slice of the site: weakest position to write
    a durable note from. Reading is still useful to it."""
    _seed(mem)
    sub = make(depth=1)
    assert "past the pager" in sub._dispatch("read_memory", {"name": "example_news"})["body"]
    before = mm.read_memory("example_news", mem)
    r = sub._dispatch("append_memory", {"name": "example_news", "heading": "h", "body": "b"})
    assert r["saved"] is None and "subagents" in r["note"]
    assert mm.read_memory("example_news", mem) == before
    assert not (sub.run_dir / "memory_writes.json").exists()


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

def test_the_three_memory_tools_are_declared_once_each(make):
    names = [t["function"]["name"] for t in make()._tools_schema(1)]
    assert [names.count(n) for n in ("read_memory", "create_memory", "append_memory")] == [1, 1, 1]
    assert len(names) == len(set(names))


def test_create_requires_the_fields_that_are_the_index_entry():
    """description and load_when are what a future run reads to decide whether
    to open the note. Optional, they get skipped and the note is unreachable."""
    req = _tool("create_memory")["parameters"]["required"]
    assert {"name", "description", "load_when", "heading", "body"} <= set(req)


def test_no_reasoning_strips_only_reasoning(make):
    x = make()
    x.no_reasoning = True
    params = next(t["function"]["parameters"] for t in x._tools_schema(1)
                  if t["function"]["name"] == "create_memory")
    assert "reasoning" not in params["properties"]
    assert params["required"] == ["name", "description", "load_when", "heading", "body"]


def test_every_memory_result_is_json_serialisable(mem, make):
    x = make()
    results = [
        x._dispatch("create_memory", {"name": "n", "description": "d", "load_when": [],
                                      "heading": "h", "body": "b"}),
        x._dispatch("append_memory", {"name": "n", "heading": "h2", "body": "b2"}),
        x._dispatch("read_memory", {"name": "n"}),
        x._dispatch("read_memory", {"name": "absent"}),
    ]
    assert json.loads(json.dumps(results, default=str))


# --------------------------------------------------------------------------
# Design invariants carried by wording
# --------------------------------------------------------------------------

@pytest.mark.parametrize("phrase", [
    "never where to stop looking",     # expand-only
    "the audit wins",                  # coverage beats memory
    "inventory to sweep",              # families are not a complete map
])
def test_the_prompt_still_states_the_expand_only_rule(phrase):
    assert phrase in explorer_mod._SYSTEM_PROMPT


def test_the_loop_has_a_step_for_reading_and_one_for_writing():
    """The numbered loop is the checklist the model actually follows, and every
    tool it uses reliably has a step in it. Memory had none, which is the
    likeliest reason only 2 of 5 runs wrote anything. The write sits on the same
    step as save_explore_strategy because that step always runs."""
    loop = explorer_mod._SYSTEM_PROMPT.split("Your loop:")[1].split("Explore strategy contract")[0]
    assert "read_memory" in loop
    assert "create_memory or append_memory" in loop
    assert loop.index("read_memory") < loop.index("create_memory")


def test_the_loop_still_inspects_the_seed_after_reading_memory():
    """Memory may shorten a hunt, never the observation step."""
    loop = explorer_mod._SYSTEM_PROMPT.split("Your loop:")[1].split("Explore strategy contract")[0]
    assert "fetch_url anyway" in loop


@pytest.mark.parametrize("phrase", [
    "Before you finish, write a note",       # writing is prompted at all
    "Record HOW to reach pages",             # mechanism, not yield
    "absent, empty, or merely duplicates",   # the ban that carries expand-only
    "skip a source you did not find",        # why it matters
])
def test_the_prompt_still_states_the_writing_rules(phrase):
    """These moved out of append_memory's description after live runs showed
    two problems: only 2 of 5 runs wrote anything (nothing in the prompt
    mentioned writing), and the notes that were written broke the rules the
    description already stated. A tool description is read once the model has
    decided to write; it cannot prompt the decision itself."""
    assert phrase in explorer_mod._SYSTEM_PROMPT


@pytest.mark.parametrize("phrase", [
    "only add somewhere to look",   # expand-only, stated on the write side
    "never a place to avoid going", # trap signatures name a signal, not a location
    "URL lists",                    # the corpus lives in docs
    "counts",                       # a remembered count becomes a target
    "discover() code",              # that is the strategy store
    "one fetch of the seed",        # don't pay to store what's cheap to observe
    "how you should work",          # method stays in the prompt, human-reviewed
    "where it is reviewed",         # ...and says why
])
def test_the_prompt_still_states_what_is_not_memory(phrase):
    """These lived in append_memory's description until the rules moved into
    the prompt, and all eight were lost in the move. The method-lesson one
    matters most: a model-written procedure note is how pollution turns
    structural, and it is the only exclusion protecting the prompt itself."""
    write = explorer_mod._SYSTEM_PROMPT.split("Writing memory")[1].split("Subagents")[0]
    assert phrase in write


@pytest.mark.parametrize("phrase", [
    "no XML sitemap",                        # a real absence claim we saw
    "The corpus is 21 articles",             # a real count we saw
    "only repeat what the homepage lists",   # an absence in disguise
])
def test_the_prompt_shows_what_a_bad_note_looks_like(phrase):
    """Abstract prohibition did not bind: the ban was already in the tool
    description when these exact notes were written. The examples are the
    fix, so they are worth pinning."""
    assert phrase in explorer_mod._SYSTEM_PROMPT


def test_append_memory_still_sets_the_evidence_bar():
    assert "demonstrated by executing" in _tool("append_memory")["description"]
    assert "not as the complete set" in _tool("append_memory")["description"]


def test_the_write_rules_live_in_one_place():
    """Two copies of a rule drift apart on the first edit. The tool
    descriptions point at the prompt instead of restating it."""
    for tool in ("create_memory", "append_memory"):
        assert "absent, empty, or merely duplicates" not in _tool(tool)["description"]
    assert "Writing memory" in _tool("append_memory")["description"]
    assert "append_memory" in _tool("create_memory")["description"]


@pytest.mark.parametrize("tool", ["create_memory", "append_memory"])
def test_body_says_the_heading_is_not_to_be_repeated(tool):
    """Live runs wrote the heading again as the first line of the body, so it
    rendered twice."""
    props = _tool(tool)["parameters"]["properties"]
    assert "do not repeat it here" in props["body"]["description"]
    assert props["heading"]["description"]
