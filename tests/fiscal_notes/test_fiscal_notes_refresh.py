"""``refresh`` and the population check, offline: a small git repository, canned answers, fake scorers."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fn_canned import PROVENANCE, YEARS, make_res
from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.simulator.web import CODE_PATHS
from test_fiscal_notes_ask import CG_BLANK, CG_TEXT, TOP, TOP_TEXT, args
from test_fiscal_notes_report import Page, YearlyScorer, run

from fiscal_notes import ask, freshness, refresh
from fiscal_notes import report as rp
from fiscal_notes import translator as tr
from fiscal_notes.cli import main
from fiscal_notes.note import render_note
from fiscal_notes.score import build_result

CURRENT_STATE = {"current": True, "behind": [], "dirty": [], "unknown": None,
                 "built": {"git_sha": "9999999", "created_at": "2026-11-26T00:00:00+00:00"}}
BEHIND = {**CURRENT_STATE, "current": False, "behind": [f"packages/tax_modeler/src/f{i}.py" for i in range(5)]}


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")
    monkeypatch.setenv("CF_RUNS_DIR", str(tmp_path / "runs"))
    # the figures' code is committed and unchanged, whatever state this checkout is in
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: [])


def scorer_of(mid=(10.0, 20.0, 30.0, 40.0, 50.0), state=None, fail=()):
    def scorer(path):
        if Path(path).name.split(".")[0] in fail:
            raise ask.ScoreError(f"cannot score {path} <today>")
        spec = IncomeTaxSpec.from_dict(yaml.safe_load(Path(path).read_text()))
        provenance = PROVENANCE if state is None else {**PROVENANCE, "population_state": state}
        return build_result(spec, make_res(mid=mid), YEARS, 2027, provenance)
    return scorer


def loader(shape=(2.0, 0.75, 0.75, 0.75, 0.75)):
    return lambda population: (YearlyScorer(shape), YEARS)


def make(tmp_path, name="a_plan", text=TOP_TEXT, reply=TOP, **kw):
    assert run(tmp_path, text, reply, name=name, scorer=kw.pop("scorer", scorer_of()), **kw) == 0
    return tmp_path / "out" / f"{name}.run.json"


def do(root, *, scorer=None, state=CURRENT_STATE, shape=(2.0, 0.75, 0.75, 0.75, 0.75), check=False,
       rebuild_model=False, no_pdf=False, paths=None, **kw):
    a = type("A", (), {"paths": [str(p) for p in (paths or [root])], "check": check,
                       "rebuild_model": rebuild_model, "no_pdf": no_pdf})()
    return refresh.cmd_refresh(a, scorer or scorer_of(), scorer_loader=loader(shape), states=lambda d: state, **kw)


def files(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- the population


def git(repo, *a) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *a], check=True, capture_output=True, text=True).stdout


def small_repo(tmp_path, monkeypatch):
    monkeypatch.undo()                      # the real changed_since
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")
    repo = tmp_path / "repo"
    code = repo / "packages" / "tax_modeler" / "src"
    (code / "tests").mkdir(parents=True)
    git(repo, "init", "-q")
    for name in ("a.py", "b.py", "notes.md", "tests/test_a.py"):
        (code / name).write_text("one\n")
    (repo / "elsewhere.py").write_text("one\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "one")
    return repo, code, git(repo, "rev-parse", "--short", "HEAD").strip()


def population(tmp_path, built, base=None, credits=None):
    d = tmp_path / "pop"
    d.mkdir(exist_ok=True)

    def stamp(sha):
        return {"git_sha": sha, "created_at": "2026-12-22T00:00:00+00:00"}

    (d / "population.json").write_text(json.dumps({"built": stamp(built), "calibrated_base": stamp(base or built)}))
    (d / "credits.json").write_text(json.dumps({"source": stamp(credits or built)}))
    return d


def test_population_current_then_behind(tmp_path, monkeypatch):
    repo, code, first = small_repo(tmp_path, monkeypatch)
    for path in (code / "notes.md", code / "tests" / "test_a.py", repo / "elsewhere.py"):
        path.write_text("two\n")
    (code / "untracked.py").write_text("x\n")
    state = freshness.population_state(population(tmp_path, first), repo)
    assert state["current"] and state["behind"] == [] and freshness.sentence(state) is None

    (code / "a.py").write_text("two\n")                          # committed
    git(repo, "add", "packages/tax_modeler/src/a.py")
    git(repo, "commit", "-qm", "two")
    second = git(repo, "rev-parse", "--short", "HEAD").strip()
    (code / "b.py").write_text("two\n")                          # not committed
    want = ["packages/tax_modeler/src/a.py", "packages/tax_modeler/src/b.py"]
    assert freshness.population_state(population(tmp_path, first), repo)["behind"] == want
    # measured from the oldest of the three commits
    for kw in ({"base": first}, {"credits": first}):
        state = freshness.population_state(population(tmp_path, second, **kw), repo)
        assert state["behind"] == want and not state["current"]
    assert freshness.population_state(population(tmp_path, second), repo)["behind"] == want[1:]


def test_a_base_made_again_unchanged_is_not_behind(tmp_path, monkeypatch):
    """The chain keeps an identical base, old commit and all; its run's manifest says it was made again."""
    repo, code, first = small_repo(tmp_path, monkeypatch)
    (code / "a.py").write_text("two\n")
    git(repo, "commit", "-qam", "two")
    second = git(repo, "rev-parse", "--short", "HEAD").strip()
    pop = population(tmp_path, second, base=first)
    meta = json.loads((pop / "population.json").read_text())
    meta["calibrated_base"]["created_at"] = "2026-12-21T00:00:00+00:00"
    (pop / "population.json").write_text(json.dumps(meta))
    manifest = tmp_path / freshness.BASE_RUN / "manifest.json"
    manifest.parent.mkdir()
    for ran, sha, current in (("2026-12-21T12:00:00+00:00", second, True),
                              ("2026-12-21T12:00:00+00:00", first, False),        # made again, on the old code
                              ("2026-12-20T00:00:00+00:00", second, False),       # before this base
                              ("2026-12-23T00:00:00+00:00", second, False),       # after the population was built
                              ("not a time", second, False)):
        manifest.write_text(json.dumps({"git_sha": sha, "created_at": ran}))
        assert freshness.population_state(pop, repo)["current"] is current, (ran, sha)
    manifest.unlink()
    assert not freshness.population_state(pop, repo)["current"]


def test_population_dirty_unknown_and_missing(tmp_path, monkeypatch):
    repo, _, first = small_repo(tmp_path, monkeypatch)
    state = freshness.population_state(population(tmp_path, f"{first}-dirty"), repo)
    assert not state["current"] and "uncommitted code" in freshness.sentence(state)
    for sha in ("0123abc", "unknown", ""):
        state = freshness.population_state(population(tmp_path, sha), repo)
        assert not state["current"] and "Cannot tell" in freshness.sentence(state)
    assert not freshness.population_state(population(tmp_path, first), tmp_path / "no_git")["current"]
    assert not freshness.population_state(tmp_path / "nothing", repo)["current"]


def test_the_paths_cover_the_builders():
    assert set(CODE_PATHS) <= set(freshness.number_paths())
    assert freshness.is_source("packages/units_rs/rust/lib.rs") and not freshness.is_source("a/README.md")


def test_only_what_a_report_passes_through_counts(monkeypatch):
    changed = ["fiscal_notes/examples/x.json", "fiscal_notes/hub.py", "fiscal_notes/report.py", "tax_law/cli.py"]
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: changed)
    assert freshness.report_changed_since("abc") == ["fiscal_notes/report.py"]
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: None)
    assert freshness.report_changed_since("abc") is None

    loaded = subprocess.run([sys.executable, "-c", "import sys, fiscal_notes.ask; print(*sys.modules)"],
                            cwd=freshness.REPO, check=True, capture_output=True, text=True).stdout.split()
    assert "fiscal_notes.report" in loaded
    for path in freshness.NOT_IN_A_REPORT:
        assert (freshness.REPO / path).exists(), path
        assert path.removesuffix(".py").replace("/", ".") not in loaded


# --------------------------------------------------------------------------- warnings on a scored report


def test_a_stale_population_is_said_everywhere(tmp_path, capsys):
    make(tmp_path, scorer=scorer_of(state=BEHIND))
    shown = capsys.readouterr().out
    page = Page((tmp_path / "out" / "a_plan.report.html").read_text())
    note = (tmp_path / "out" / "a_plan.note.md").read_text()
    assert "WARNING: 5 files behind the figures" in shown and "f2.py and 2 more" in shown
    assert freshness.REBUILD in shown and "- WARNING: 5 files" in note
    assert "population may be out of date" in page.text and "f0.py" in page.text


def test_a_current_population_adds_no_line_and_names_both_commits(tmp_path, capsys):
    make(tmp_path, scorer=scorer_of(state=CURRENT_STATE))
    score = json.loads((tmp_path / "out" / "a_plan.score.json").read_text())
    reading = ask.load_reading(tmp_path / "out" / "a_plan.reading.json")
    translation = ask.note_translation(reading, None, None, None)
    with_state = render_note(translation, score)
    del score["provenance"]["population_state"]
    assert with_state == render_note(translation, score) and "WARNING" not in capsys.readouterr().out
    text = Page((tmp_path / "out" / "a_plan.report.html").read_text()).text
    assert "model abc1234, population 9999999 (Nov 26, 2026)" in text
    assert "Population commit 9999999, built November 26, 2026" in text and "may be out of date" not in text


# --------------------------------------------------------------------------- the saved settings


@pytest.mark.parametrize("kw, want", [
    ({"raise_": 50.0}, {"raise": 50.0, "set": None, "every_year": False}),
    ({"raise_": 50.0, "every_year": True}, {"raise": 50.0, "every_year": True}),
    ({"set": 9.0, "title": "Gains", "no_stress": True}, {"set": 9.0, "title": "Gains", "no_stress": True}),
])
def test_settings_round_trip(tmp_path, kw, want):
    path = make(tmp_path, text=CG_TEXT, reply=CG_BLANK, **kw)
    saved = json.loads(path.read_text())
    assert want.items() <= saved.items() and saved["reading"] == "a_plan.reading.json"
    assert saved["population"] is None
    before = (tmp_path / "out" / "a_plan.spec.yaml").read_text()
    assert do(tmp_path / "out") == 0
    assert (tmp_path / "out" / "a_plan.spec.yaml").read_text() == before
    again = json.loads(path.read_text())
    assert {k: again[k] for k in want} == want and again["last_refresh"]["status"] == "current"


def test_no_blank_round_trip(tmp_path):
    saved = json.loads(make(tmp_path).read_text())
    assert (saved["raise"], saved["set"], saved["every_year"]) == (None, None, False)
    assert do(tmp_path / "out") == 0


def test_every_year_beside_the_reading_above(tmp_path):
    make(tmp_path, text=CG_TEXT, reply=CG_BLANK, raise_=50.0)
    reading = tmp_path / "out" / "a_plan.reading.json"
    assert ask.cmd_confirm(args(reading=str(reading), raise_=50.0, every_year=True,
                                out=str(reading.parent / "every_year")),
                           scorer_of(), scorer_loader=loader()) == 0
    path = reading.parent / "every_year" / "a_plan.run.json"
    assert json.loads(path.read_text())["reading"] == "../a_plan.reading.json"
    assert do(tmp_path / "out") == 0
    index = (tmp_path / "out" / "index.md").read_text()
    assert "[every_year/a_plan](every_year/a_plan.report.html)" in index and "[a_plan](a_plan.report.html)" in index
    assert json.loads(path.read_text())["reading"] == "../a_plan.reading.json"


def test_ask_again_removes_the_run_file(tmp_path):
    path = make(tmp_path)
    ask.discard_outputs(path.parent, "a_plan")
    assert not list(path.parent.iterdir())


def test_a_report_that_fails_leaves_no_run_file(tmp_path):
    path = make(tmp_path)

    def broken(spec):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        ask.cmd_confirm(args(reading=str(path.parent / "a_plan.reading.json")), broken)
    assert not path.exists()


# --------------------------------------------------------------------------- refresh


def test_unchanged(tmp_path, capsys, monkeypatch):
    make(tmp_path)
    out = tmp_path / "out"

    def never(*a, **k):
        raise AssertionError("a language model was called")

    monkeypatch.setattr(tr, "run_claude", never)
    capsys.readouterr()
    assert do(out) == 0
    shown = capsys.readouterr().out
    assert "nothing" in shown and "+30.0" in shown
    assert "| current |" in (out / "index.md").read_text()
    assert not [p for p in out.iterdir() if p.name.startswith(refresh.SCRATCH)]


def test_moved(tmp_path, capsys):
    path = make(tmp_path)
    capsys.readouterr()
    assert do(tmp_path / "out", scorer=scorer_of(mid=(11.0, 21.0, 31.0, 41.0, 51.0))) == 0
    shown = capsys.readouterr().out
    assert "yearly average +30.0 -> +31.0" in shown and "2027 +10.0 -> +11.0" in shown
    last = json.loads(path.read_text())["last_refresh"]
    assert (last["before"]["average"], last["after"]["average"], last["status"]) == (30.0, 31.0, "moved")
    assert "+$31.0M" in (tmp_path / "out" / "a_plan.report.html").read_text()


def test_a_change_too_small_to_print_is_not_a_move(tmp_path):
    path = make(tmp_path)
    do(tmp_path / "out", scorer=scorer_of(mid=(10.001, 20.0, 30.0, 40.0, 50.0)))
    assert json.loads(path.read_text())["last_refresh"]["status"] == "current"


def test_a_changed_solved_figure(tmp_path, capsys):
    make(tmp_path, text=CG_TEXT, reply=CG_BLANK, raise_=50.0)
    capsys.readouterr()
    assert do(tmp_path / "out", shape=(1.0,) * 5) == 0
    shown = capsys.readouterr().out
    assert "filled figure" in shown and "missed years" in shown


def test_one_failure_among_several_then_success(tmp_path, capsys):
    for name in ("a_plan", "b_plan", "c_plan"):
        path = make(tmp_path, name=name)
    out = tmp_path / "out"
    old, note = (out / "b_plan.score.json").read_bytes(), (out / "b_plan.note.md").read_text()
    (out / "b_plan.report.pdf").write_bytes(b"%PDF old\n%%EOF")
    capsys.readouterr()
    failing = scorer_of(mid=(11.0, 20.0, 30.0, 40.0, 50.0), fail=("b_plan",))
    assert do(out, scorer=failing) == 1
    page = (out / "b_plan.report.html").read_text()
    text = Page(page).text
    assert "Out of date: do not quote" in text and "Draft estimate, not reviewed" not in text
    assert "cannot score b_plan.spec.yaml <today>" in text and "&lt;today&gt;" in page
    assert str(tmp_path) not in page and "+$30.0M" in page
    assert not (out / "b_plan.report.pdf").exists() and (out / "b_plan.score.json").read_bytes() == old
    for name in ("a_plan", "c_plan"):
        assert "+$30.2M" in (out / f"{name}.report.html").read_text()
    assert "| out of date |" in (out / "index.md").read_text()

    assert do(out, scorer=failing) == 1                              # twice: one callout
    assert (out / "b_plan.report.html").read_text().count("Do not quote this report") == 1
    assert json.loads((out / "b_plan.run.json").read_text())["last_refresh"]["status"] == "out of date"

    marked = (out / "b_plan.note.md").read_text()
    assert marked.startswith(note.partition("\n")[0]) and marked.count("OUT OF DATE: do not quote") == 1

    assert do(out) == 0
    assert "OUT OF DATE" not in (out / "b_plan.note.md").read_text()
    text = (out / "b_plan.report.html").read_text()
    assert "do not quote" not in text.lower() and "Draft estimate, not reviewed" in text
    assert path.exists()


def test_the_marked_page_is_printed_again(tmp_path, monkeypatch):
    make(tmp_path)
    out = tmp_path / "out"
    (out / "a_plan.report.pdf").write_bytes(b"old")
    printed = []

    def write_pdf(page, pdf):
        printed.append(page.read_text())
        pdf.write_bytes(b"new")

    monkeypatch.setattr(rp, "write_pdf", write_pdf)
    assert do(out, scorer=scorer_of(fail=("a_plan",))) == 1
    assert "Out of date: do not quote" in printed[0] and (out / "a_plan.report.pdf").read_bytes() == b"new"


def test_no_answer_to_the_solve(tmp_path):
    make(tmp_path, text=CG_TEXT, reply=CG_BLANK, raise_=50.0)
    assert do(tmp_path / "out", shape=(0.0,) * 5) == 1
    text = Page((tmp_path / "out" / "a_plan.report.html").read_text()).text
    assert "Out of reach" in text and "do not quote" in text


def test_a_tampered_reading_and_a_title_with_markup(tmp_path, capsys):
    make(tmp_path, title="<b>Bold</b> | plan")
    out = tmp_path / "out"
    assert do(out) == 0
    assert "&lt;b>Bold&lt;/b> \\| plan" in (out / "index.md").read_text()
    reading = out / "a_plan.reading.json"
    reading.write_text(reading.read_text().replace("14", "15"))
    capsys.readouterr()
    assert do(out) == 1
    assert "has changed since this report was made" in capsys.readouterr().out
    page = (out / "a_plan.report.html").read_text()
    assert "<b>Bold" not in page and "do not quote" in page


def test_a_stale_population_writes_nothing(tmp_path, capsys):
    make(tmp_path)
    before = files(tmp_path / "out")
    assert do(tmp_path / "out", state=BEHIND) == 1
    shown = capsys.readouterr().err
    assert all(f in shown for f in BEHIND["behind"]) and files(tmp_path / "out") == before


def test_rebuild_model(tmp_path, monkeypatch, capsys):
    make(tmp_path)
    called = []
    assert do(tmp_path / "out", rebuild_model=True, rebuild=lambda: called.append(1) or 0) == 2
    assert not called                                   # another checkout's runs directory
    monkeypatch.setenv("CF_RUNS_DIR", str(refresh.REPO / "runs"))
    before = files(tmp_path / "out")
    assert do(tmp_path / "out", rebuild_model=True, rebuild=lambda: 1) == 1 and files(tmp_path / "out") == before
    assert do(tmp_path / "out", rebuild_model=True, rebuild=lambda: called.append(1) or 0) == 0 and called == [1]


def test_check_writes_nothing(tmp_path, capsys, monkeypatch):
    make(tmp_path, scorer=scorer_of(state=CURRENT_STATE))
    out = tmp_path / "out"
    before = files(out)
    capsys.readouterr()
    assert do(out, check=True) == 0 and "a_plan: current" in capsys.readouterr().out
    newer = {**CURRENT_STATE, "built": {"git_sha": "9999999", "created_at": "2026-12-23T00:00:00+00:00"}}
    assert do(out, check=True, state=newer) == 1 and "scored on population" in capsys.readouterr().out
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: ["fiscal_notes/report.py"])
    assert do(out, check=True) == 1 and "code changed since model commit" in capsys.readouterr().out
    assert files(out) == before


def test_no_run_file(tmp_path, capsys):
    path = make(tmp_path)
    path.unlink()
    before = files(path.parent)
    capsys.readouterr()
    assert do(path.parent) == 1
    assert refresh.NO_RUN_FILE in capsys.readouterr().out
    after = files(path.parent)
    assert after.pop("index.md") and after == before


def test_a_run_file_by_name_and_the_default_root(tmp_path, capsys):
    path = make(tmp_path)
    assert do(None, paths=[path]) == 0 and not (path.parent / "index.md").exists()
    default = tmp_path / "runs" / "fiscal_notes" / "ask"
    default.parent.mkdir(parents=True)
    shutil.copytree(path.parent, default / "a_plan")
    assert main(["refresh", "--check"], scorer=scorer_of()) == 1          # the real population check
    assert "a_plan/a_plan: out of date" in capsys.readouterr().out
    assert main(["refresh", str(tmp_path / "nowhere")]) == 2
