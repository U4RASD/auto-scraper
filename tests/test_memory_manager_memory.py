"""Memory-note behaviour in memory_manager.

These pin design decisions, not just current behaviour. Several assertions
exist because the opposite was chosen deliberately: load_when is NOT
validated, read_memory does NOT render ages, append_memory DOES still
auto-create for the extraction agent. If one of those starts failing, the
question is whether the design changed on purpose.
"""
import re
from datetime import datetime, timedelta, timezone

import pytest

from config import MEMORY_STALE_AFTER_DAYS
from core import memory_manager as mm

STAMP_RE = re.compile(r"^written: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)$", re.M)


@pytest.fixture
def agent_dir(tmp_path, monkeypatch):
    """Point the module default at a tmpdir.

    Rebinding the module global has to work: the functions resolve the
    default inside the body precisely so it can be steered this way. A
    default bound in the signature would silently ignore this and the tests
    would run against the real memory/ directory.
    """
    d = tmp_path / "memory" / "agent"
    d.mkdir(parents=True)
    monkeypatch.setattr(mm, "AGENT_MEMORY_DIR", d)
    return d


@pytest.fixture
def explorer_dir(tmp_path):
    # Deliberately NOT created: memory_manager must make it at point of use.
    return tmp_path / "memory" / "explorer"


# --------------------------------------------------------------------------
# The extraction agent's call sites. These four calls are what agent.py does
# today; all of them must keep working unchanged.
# --------------------------------------------------------------------------

def test_agent_list_read_append_unchanged(agent_dir):
    assert mm.list_memories() == []
    mm.append_memory("failures", "A lesson", "body text")
    assert [m["name"] for m in mm.list_memories()] == ["failures"]
    assert "## A lesson" in mm.read_memory("failures")


def test_agent_append_still_auto_creates(agent_dir):
    """auto_create defaults True *for the agent's sake*. The Explorer opts out."""
    mm.append_memory("brand_new", "h", "b")
    assert (agent_dir / "brand_new.md").exists()


def test_read_memory_miss_is_prose_not_an_exception(agent_dir):
    assert mm.read_memory("absent").startswith("(no memory file")


def test_module_global_is_resolved_at_call_time(tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "x.md").write_text("---\nname: x\ndescription: d\n---\n", encoding="utf-8")
    monkeypatch.setattr(mm, "AGENT_MEMORY_DIR", other)
    assert [m["name"] for m in mm.list_memories()] == ["x"]


# --------------------------------------------------------------------------
# create_memory
# --------------------------------------------------------------------------

def test_create_writes_frontmatter_and_first_note(explorer_dir):
    w = mm.create_memory(
        "example_news", "Access and enumeration", ["example.com", "drupal"],
        "Pagination via ?page=N", "Keeps returning results past the pager.",
        explorer_dir,
    )
    text = w.path.read_text(encoding="utf-8")
    assert "name: example_news" in text
    assert "## Pagination via ?page=N" in text
    assert "Keeps returning results past the pager." in text
    assert mm.list_memories(explorer_dir) == [{
        "name": "example_news",
        "description": "Access and enumeration",
        "load_when": ["example.com", "drupal"],
    }]


def test_create_makes_the_directory(explorer_dir):
    assert not explorer_dir.exists()
    mm.create_memory("n", "d", [], "h", "b", explorer_dir)
    assert explorer_dir.is_dir()


def test_a_failed_create_leaves_no_note_behind(explorer_dir, monkeypatch):
    """Create is one write, so a failure part-way leaves nothing rather than a
    note with a description and no body.

    That half-state was the bad one: it shows up in the next run's index
    promising a subject, reads as empty, and cannot be repaired — create
    refuses because the file exists, and the Explorer's append refuses because
    auto_create is off for it."""
    def boom(*a, **k):
        raise RuntimeError("disk went away mid-write")
    monkeypatch.setattr(mm, "_section", boom)

    with pytest.raises(RuntimeError):
        mm.create_memory("half", "a description", ["x"], "h", "b", explorer_dir)

    assert not (explorer_dir / "half.md").exists()
    assert mm.list_memories(explorer_dir) == []


def test_create_and_append_render_the_same_section_shape(explorer_dir):
    """One renderer, so the stamp regex that read_memory ages by matches a
    created note and an appended one identically."""
    mm.create_memory("n", "d", [], "First", "one", explorer_dir)
    mm.append_memory("n", "Second", "two", explorer_dir)
    text = (explorer_dir / "n.md").read_text(encoding="utf-8")

    assert len(STAMP_RE.findall(text)) == 2
    assert "\n## First\nwritten: " in text
    assert "\n## Second\nwritten: " in text


def test_create_refuses_to_overwrite_and_leaves_the_file_intact(explorer_dir):
    mm.create_memory("n", "first", [], "h", "original body", explorer_dir)
    before = mm.read_memory("n", explorer_dir)
    with pytest.raises(FileExistsError, match="append_memory"):
        mm.create_memory("n", "second", [], "h2", "clobbering body", explorer_dir)
    assert mm.read_memory("n", explorer_dir) == before


def test_load_when_accepts_a_bare_string_and_none(explorer_dir):
    mm.create_memory("a", "d", "drupal", "h", "b", explorer_dir)
    mm.create_memory("b", "d", None, "h", "b", explorer_dir)
    by_name = {m["name"]: m for m in mm.list_memories(explorer_dir)}
    assert by_name["a"]["load_when"] == ["drupal"]
    assert by_name["b"]["load_when"] == []


def test_load_when_is_not_validated(explorer_dir):
    """Deliberate: nothing joins on load_when, it is prose the model reads.
    A vocabulary would only reject something reasonable we didn't foresee."""
    odd = ["platform:drupal", "*.example.com", "anything at all"]
    mm.create_memory("n", "d", odd, "h", "b", explorer_dir)
    assert mm.list_memories(explorer_dir)[0]["load_when"] == odd


def test_yaml_hostile_description_round_trips(explorer_dir):
    """An f-string would emit unquoted YAML here and the file would raise on
    every later load, taking the whole index down with it."""
    nasty = "colon: yes | pipe > gt # hash & amp * star ! bang % pct @ at ` tick"
    mm.create_memory("n", nasty, [], "h", "b", explorer_dir)
    assert mm.list_memories(explorer_dir)[0]["description"] == nasty


def test_description_is_flattened_on_write_and_on_read(explorer_dir):
    """Both sides, checked separately: the index flattens defensively, but the
    stored value must be one line too, or a hand-read of the file disagrees
    with the index and the second flatten hides the first going missing."""
    w = mm.create_memory("n", "line one\nline two", [], "h", "b", explorer_dir)
    frontmatter_block = w.path.read_text(encoding="utf-8").split("---")[1]
    stored = [l for l in frontmatter_block.splitlines() if l.startswith("description:")]
    assert stored == ["description: line one line two"]
    assert mm.list_memories(explorer_dir)[0]["description"] == "line one line two"


def test_index_flattens_a_description_it_did_not_write(explorer_dir):
    """Notes can arrive hand-edited or from elsewhere; the index must still be
    one line per note."""
    explorer_dir.mkdir(parents=True)
    (explorer_dir / "h.md").write_text(
        "---\nname: h\ndescription: |\n  one\n  two\n---\n", encoding="utf-8")
    assert mm.list_memories(explorer_dir)[0]["description"] == "one two"


# --------------------------------------------------------------------------
# append_memory
# --------------------------------------------------------------------------

def test_append_strict_refuses_to_create(explorer_dir):
    explorer_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="create_memory"):
        mm.append_memory("ghost", "h", "b", explorer_dir, auto_create=False)
    assert not (explorer_dir / "ghost.md").exists()


def test_append_adds_a_section_without_touching_frontmatter(explorer_dir):
    mm.create_memory("n", "desc", ["x"], "first", "one", explorer_dir)
    mm.append_memory("n", "second", "two", explorer_dir, auto_create=False)
    text = mm.read_memory("n", explorer_dir)
    assert len(re.findall(r"^## ", text, re.M)) == 2
    assert mm.list_memories(explorer_dir)[0]["description"] == "desc"


def test_heading_is_flattened(explorer_dir):
    mm.create_memory("n", "d", [], "multi\nline  heading", "b", explorer_dir)
    assert "## multi line heading" in mm.read_memory("n", explorer_dir)


# --------------------------------------------------------------------------
# Names reaching the filesystem
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "../../etc/passwd", "a/b", "a\\b", "Upper", "", "-lead", "..",
    "x.md", "x\x00y", "ﬁle", None, 7,
])
def test_bad_names_are_rejected_before_touching_disk(explorer_dir, bad):
    with pytest.raises(ValueError):
        mm.create_memory(bad, "d", [], "h", "b", explorer_dir)
    with pytest.raises(ValueError):
        mm.append_memory(bad, "h", "b", explorer_dir, auto_create=False)


def test_read_memory_answers_a_bad_name_in_prose(explorer_dir):
    """Reads never raise: a bad name should read like a miss, not derail a run."""
    assert "invalid memory name" in mm.read_memory("../../etc/passwd", explorer_dir)


# --------------------------------------------------------------------------
# The written: stamp
# --------------------------------------------------------------------------

def test_stamp_is_injected_under_the_heading(explorer_dir):
    mm.create_memory("n", "d", [], "Heading", "body", explorer_dir)
    assert re.search(r"^## Heading\nwritten: \d{4}", mm.read_memory("n", explorer_dir), re.M)


def test_returned_stamp_is_the_one_in_the_file(explorer_dir):
    """The audit log joins on this. If the write re-read the clock instead of
    returning what it recorded, the two could land on different seconds."""
    w = mm.create_memory("n", "d", [], "h", "b", explorer_dir)
    assert STAMP_RE.findall(w.path.read_text(encoding="utf-8")) == [w.written]


def test_a_stamp_in_the_body_does_not_displace_the_injected_one(explorer_dir):
    mm.create_memory("n", "d", [], "h", "written: 1999-01-01T00:00:00Z", explorer_dir)
    stamps = STAMP_RE.findall(mm.read_memory("n", explorer_dir))
    assert "1999-01-01T00:00:00Z" in stamps
    assert len(stamps) == 2 and stamps[0] != "1999-01-01T00:00:00Z"


# --------------------------------------------------------------------------
# Index robustness
# --------------------------------------------------------------------------

def test_one_corrupt_note_does_not_take_the_index_down(explorer_dir):
    """The index is rebuilt every run, so a raise here kills the agent before
    its first iteration. Memory is advisory and must never be able to do that."""
    mm.create_memory("good", "fine", [], "h", "b", explorer_dir)
    (explorer_dir / "broken.md").write_text(
        "---\nname: broken\ndescription: [unclosed\n---\n\nb\n", encoding="utf-8")
    assert [m["name"] for m in mm.list_memories(explorer_dir)] == ["good"]


def test_missing_directory_lists_empty_rather_than_raising(tmp_path):
    assert mm.list_memories(tmp_path / "nope") == []


def test_frontmatter_without_name_falls_back_to_the_filename(explorer_dir):
    explorer_dir.mkdir(parents=True)
    (explorer_dir / "stem.md").write_text("---\ndescription: d\n---\n", encoding="utf-8")
    assert mm.list_memories(explorer_dir)[0]["name"] == "stem"


def test_namespaces_are_independent(agent_dir, explorer_dir):
    mm.create_memory("shared", "agent side", [], "h", "agent body")
    mm.create_memory("shared", "explorer side", [], "h", "explorer body", explorer_dir)
    assert "agent body" in mm.read_memory("shared")
    assert "explorer body" in mm.read_memory("shared", explorer_dir)


# --------------------------------------------------------------------------
# render_memory_for_model
# --------------------------------------------------------------------------

def _note(*ages_in_days, now=None):
    now = now or datetime.now(timezone.utc)
    out = "---\nname: n\n---\n"
    for i, age in enumerate(ages_in_days):
        ts = (now - timedelta(days=age)).strftime("%Y-%m-%dT%H:%M:%SZ")
        out += f"\n## section {i}\nwritten: {ts}\n\nbody\n"
    return out


@pytest.mark.parametrize("age,phrase", [(0, "today"), (1, "yesterday"), (9, "9 days ago")])
def test_age_is_rendered_as_a_phrase(age, phrase):
    now = datetime.now(timezone.utc)
    assert f"({phrase})" in mm.render_memory_for_model(_note(age, now=now), now)


def test_caveat_boundary():
    """Suppressed below the threshold on purpose: printed every time it becomes
    boilerplate, so its presence has to carry information."""
    now = datetime.now(timezone.utc)
    at = mm.render_memory_for_model(_note(MEMORY_STALE_AFTER_DAYS, now=now), now)
    past = mm.render_memory_for_model(_note(MEMORY_STALE_AFTER_DAYS + 1, now=now), now)
    assert "point-in-time" not in at
    assert past.startswith("These notes are point-in-time")


def test_caveat_keys_off_the_newest_section():
    """One recent append means the file is still maintained. Both sections
    still show their own age, so the old one is not disguised."""
    now = datetime.now(timezone.utc)
    out = mm.render_memory_for_model(_note(900, 0, now=now), now)
    assert "point-in-time" not in out
    assert "(900 days ago)" in out and "(today)" in out


def test_text_without_stamps_passes_through_untouched():
    """The extraction agent's existing notes have no stamps."""
    plain = "---\nname: failures\n---\n\n## lesson\n\nbody\n"
    assert mm.render_memory_for_model(plain) == plain


def test_malformed_stamp_is_left_alone():
    bad = "## h\nwritten: not-a-date\n\nbody\n"
    assert mm.render_memory_for_model(bad) == bad


def test_future_stamp_clamps_to_today():
    now = datetime.now(timezone.utc)
    assert "(today)" in mm.render_memory_for_model(_note(-5, now=now), now)


def test_read_memory_does_not_render_ages(explorer_dir):
    """Rendering is a separate step so the agent's read path is untouched."""
    mm.create_memory("n", "d", [], "h", "b", explorer_dir)
    assert "(today)" not in mm.read_memory("n", explorer_dir)
