"""``publish --public``, offline: real report files from canned answers, a fake hub, a fake ``gh``, and real git
against a local bare repository that holds a copy of this site and its build scripts."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from test_fiscal_notes_ask import CG_BLANK, CG_TEXT, TOP, TOP_TEXT
from test_fiscal_notes_refresh import BEHIND, CURRENT_STATE, do, make, scorer_of

from fiscal_notes import ask, freshness, hub, public, publish, refresh
from fiscal_notes import report as rp
from fiscal_notes import report_parts as parts
from fiscal_notes.cli import main

REAL = freshness.REPO
MARK = "ZZLEAKZZ"
SETTINGS = {"slug": "gains-plan", "title": "Taxing Gains", "topic": "Capital gains",
            "intro": "A plan from a legislator to tax capital gains more.", "card": ""}
STRESS = [{"gains_level": "2022", "response": "low", "top_incomes": "mid", "raises_$M": v} for v in (40.0, 60.0)]


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROME_BIN", "/nonexistent/chrome")
    monkeypatch.setenv("CF_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(freshness, "changed_since", lambda *a, **k: [])
    monkeypatch.setattr(hub, "ENV_FILE", Path("/nonexistent/fiscal-notes/hub.env"))
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(name, "t")
    for name in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(name, "t@example.invalid")

    def boom(*a, **k):
        raise AssertionError("a test reached for the real token")

    monkeypatch.setattr(hub, "_security", boom)


def report(tmp_path, settings=SETTINGS, name="a_plan", text=CG_TEXT, reply=CG_BLANK, raise_=50.0, **kw):
    out = tmp_path / "runs" / "fiscal_notes" / "ask"
    assert make_in(out, name, text, reply, raise_=raise_, **kw) == 0
    run = out / f"{name}.run.json"
    if settings is not None:
        public.settings_path(run).write_text(json.dumps(settings))
    return run


def make_in(out, name, text, reply, **kw):
    """``make``, writing into ``out``."""
    staged = out.parent / "staged"
    staged.mkdir(parents=True, exist_ok=True)
    make(staged, name=name, text=text, reply=reply, **kw)
    shutil.copytree(staged / "out", out, dirs_exist_ok=True)
    return 0


def files_of(run):
    stem = run.name.removesuffix(".run.json")
    return {p.name.removeprefix(f"{stem}."): p for p in run.parent.glob(f"{stem}.*")}


def bundle(run):
    return public.read_report(run, refresh.load_run(run))


class Hub:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def approve(self, run, **change):
        data = refresh.load_run(run)
        body = publish.build_body(run, data)
        row = {"id": body["id"], "hash": body["hash"], "status": "current", "review": "approved",
               "approved_at": "2026-12-23T05:00:00Z", "updated_at": "t", **change}
        self.rows[body["id"]] = row
        return row

    def client(self):
        def transport(method, url, headers, body, timeout):
            assert method == "GET"                      # --public never writes to the hub
            return 200, "application/json", json.dumps({"estimates": list(self.rows.values())})

        return hub.HubClient("https://hub.example", credentials=("a", "b"), transport=transport,
                             route=publish.ROUTE)


# --------------------------------------------------------------------------- the saved parts


@pytest.mark.parametrize("text, reply, raise_", [(CG_TEXT, CG_BLANK, 50.0), (TOP_TEXT, TOP, None)])
def test_parts_make_the_report_byte_for_byte(tmp_path, monkeypatch, text, reply, raise_):
    monkeypatch.setattr(parts, "stress_cases", lambda solved: STRESS)
    run = report(tmp_path, text=text, reply=reply, raise_=raise_)
    made = json.loads(files_of(run)["parts.json"].read_text())
    assert set(made) == {"translation", "goal", "stress", "link"}
    assert (made["stress"] is None) == (raise_ is None)
    score = json.loads(files_of(run)["score.json"].read_text())
    page = rp.render_report(made["translation"], score, goal=made["goal"], stress=made["stress"], link=made["link"])
    assert page.encode() == files_of(run)["report.html"].read_bytes()


def test_parts_are_cleaned_up_with_the_outputs(tmp_path):
    run = report(tmp_path)
    assert files_of(run)["parts.json"].exists()
    assert do(run.parent) == 0 and files_of(run)["parts.json"].exists()
    ask.discard_outputs(run.parent, "a_plan")
    assert sorted(files_of(run)) == ["public.json"]         # the person's own file stays


# --------------------------------------------------------------------------- settings and slugs


def test_a_missing_settings_file_gets_a_template(tmp_path, capsys):
    run = report(tmp_path, settings=None)
    assert send([run], Hub()) == 1
    assert "wrote a template" in capsys.readouterr().out
    assert json.loads(public.settings_path(run).read_text()) == dict.fromkeys(public.SETTINGS, "")
    assert send([run], Hub()) == 1
    assert "has no value for: slug, title, topic, intro" in capsys.readouterr().out


@pytest.mark.parametrize("change, why", [({"slug": "Bad Slug"}, "slug must be"), ({"slug": "ab"}, "slug must be"),
                                         ({"intro": "  "}, "no value for: intro")])
def test_bad_settings(tmp_path, change, why):
    run = report(tmp_path, settings={**SETTINGS, **change})
    with pytest.raises(public.Refused, match=why):
        public.load_settings(run)


def test_card_defaults_to_the_intro(tmp_path):
    assert public.load_settings(report(tmp_path))["card"] == SETTINGS["intro"]


def test_slugs_already_taken(tmp_path):
    (tmp_path / "capital-gains").mkdir()
    (tmp_path / "data" / "mine").mkdir(parents=True)
    (tmp_path / "data" / "mine" / "plan.json").write_text('{"id": "pe_a"}')
    assert "existing page" in public.slug_problem(tmp_path, "capital-gains", "pe_b")
    assert "another estimate" in public.slug_problem(tmp_path, "mine", "pe_b")
    assert "already published as mine" in public.slug_problem(tmp_path, "other", "pe_a")
    assert "site itself" in public.slug_problem(tmp_path, "assets", "pe_a")
    assert public.slug_problem(tmp_path, "mine", "pe_a") is None
    assert public.slug_problem(tmp_path, "new-one", "pe_b") is None


# --------------------------------------------------------------------------- the gate


def refused(run, have, state=CURRENT_STATE):
    with pytest.raises(public.Refused) as e:
        public.gate(run, have, lambda d: state)
    return "\n".join(e.value.args)


def test_the_gate_passes_an_approved_current_report(tmp_path):
    run, fake = report(tmp_path), Hub()
    fake.approve(run)
    got, on = public.gate(run, fake.rows, lambda d: CURRENT_STATE)
    assert on == "2026-12-22"                       # 05:00 UTC is the evening before in Honolulu
    assert got.body["id"] in fake.rows


@pytest.mark.parametrize("change, why", [
    ({"review": "unreviewed"}, "nobody's approval stands"), ({"review": "changed"}, "nobody's approval stands"),
    ({"status": "out_of_date"}, "marked out of date"), ({"hash": "0" * 64}, "not these files"),
    ({"approved_at": None}, "no approval date")])
def test_the_gate_reads_the_hubs_row(tmp_path, change, why):
    run, fake = report(tmp_path), Hub()
    fake.approve(run, **change)
    assert why in refused(run, fake.rows)


def test_the_gate_refuses_what_is_not_current(tmp_path):
    run, fake = report(tmp_path), Hub()
    assert "not on the staff hub" in refused(run, {})
    fake.approve(run)
    assert "f0.py" in refused(run, fake.rows, BEHIND)
    assert do(run.parent, scorer=scorer_of(fail=("a_plan",))) == 1
    assert "could not rebuild" in refused(run, fake.rows)


def test_the_gate_refuses_uncommitted_model_code(tmp_path):
    run, fake = report(tmp_path), Hub()
    path = files_of(run)["score.json"]
    score = json.loads(path.read_text())
    score["provenance"]["model_tree_dirty"] = True
    path.write_text(json.dumps(score))
    made = json.loads(files_of(run)["parts.json"].read_text())
    files_of(run)["report.html"].write_text(rp.render_report(
        made["translation"], score, goal=made["goal"], stress=made["stress"], link=made["link"]))
    fake.approve(run)
    assert "uncommitted model code" in refused(run, fake.rows)


def test_the_gate_needs_matching_parts(tmp_path):
    run, fake = report(tmp_path), Hub()
    fake.approve(run)
    path = files_of(run)["parts.json"]
    made = json.loads(path.read_text())
    made["translation"]["assumed"] = ["something else"]
    path.write_text(json.dumps(made))
    assert "do not make this report page" in refused(run, fake.rows)
    path.unlink()
    assert "run `refresh` first" in refused(run, fake.rows)


def test_a_hub_without_review_stops_everything(tmp_path, capsys):
    run, fake = report(tmp_path), Hub()
    del fake.approve(run)["review"]
    assert send([run], fake) == 2
    assert "needs its update" in capsys.readouterr().err


# --------------------------------------------------------------------------- what is public


def test_nothing_but_the_allowlist_is_public(tmp_path, monkeypatch):
    monkeypatch.setattr(parts, "stress_cases", lambda solved: STRESS)
    run = report(tmp_path, settings={**SETTINGS, "note_to_self": MARK})
    paths = files_of(run)
    made = json.loads(paths["parts.json"].read_text())
    t = made["translation"]
    for key in ("name", "label", "model", "notes", "title", "filled", "bill_sha256", "verdict", "extra"):
        t[key] = MARK
    t["questions"], t["problems"], t["unscored_law"] = [MARK], [MARK], [MARK]
    for row in [*t["provisions"], *t["changes"]]:
        row["quote"] = row["extra"] = MARK
    t["provisions"][0]["summary"] = MARK
    t["not_modeled"] = [{"summary": "A corporate rate", "quote": MARK, "extra": MARK}]
    t["goal"] = {"extra": MARK}
    made["goal"]["extra"] = MARK
    for row in made["stress"]:
        row["extra"] = MARK
    score = json.loads(paths["score.json"].read_text())
    score["name"] = score["label"] = score["extra"] = MARK
    score["provenance"]["extra"] = MARK
    for row in score["distribution"]["income_class"]:
        row["extra"] = MARK
    spec = yaml.safe_load(paths["spec.yaml"].read_text())
    spec["label"], spec["name"], spec["metadata"] = MARK, "a_plan", {"filled_by_us": MARK, "model": MARK}
    paths["score.json"].write_text(json.dumps(score))
    paths["spec.yaml"].write_text(yaml.safe_dump(spec))
    paths["parts.json"].write_text(json.dumps(made))
    paths["report.html"].write_text(rp.render_report(t, score, goal=made["goal"], stress=made["stress"],
                                                     link=made["link"]))
    paths["note.md"].write_text(MARK)
    data = json.loads(run.read_text())
    data["extra"] = data["result"]["extra"] = data["title"] = MARK
    run.write_text(json.dumps(data))
    out = tmp_path / "preview"
    assert public.preview(run, out) == 0
    shown = [out / "gains-plan" / "index.html", *(out / "data" / "gains-plan").iterdir(), out / "index.html"]
    assert len(shown) == 5
    for path in shown:
        text = path.read_text()
        assert MARK not in text and "a_plan" not in text, path
    link = json.loads((out / "data" / "gains-plan" / "plan.json").read_text())["link"]
    assert MARK not in decoded(link) and "Taxing Gains" in decoded(link) and "gains-plan" in decoded(link)


def decoded(link):
    import base64

    raw = link.split("#plan=")[1]
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()


def test_a_machine_path_is_not_made_public(tmp_path):
    run = report(tmp_path, settings={**SETTINGS, "intro": "See /Users/someone/plan."})
    plan = public.plan_data(bundle(run), public.load_settings(run), approved_on=None)
    with pytest.raises(public.Refused, match="machine path"):
        public.public_files(plan)


# --------------------------------------------------------------------------- the page


def site_module():
    spec = importlib.util.spec_from_file_location("build_site_public", REAL / "scripts" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def page_of(tmp_path, plan):
    module = site_module()
    module.DATA = tmp_path / "data"
    public._write(module.DATA / plan["slug"], public.public_files(plan))
    (slug, html_out, card), = module.plan_pages()
    assert slug == plan["slug"] and card["category"] == "proposed"
    return html_out, card


def made_plan(tmp_path, monkeypatch, **change):
    monkeypatch.setattr(parts, "stress_cases", lambda solved: STRESS)
    run = report(tmp_path)
    plan = public.plan_data(bundle(run), public.load_settings(run), approved_on="2026-12-22")
    return {**plan, **change}


def years(plan, values):
    return [{**r, "mid": v, "low": v - 1, "high": v + 1, "static_mid": v} for r, v in zip(plan["revenue"], values,
                                                                                         strict=True)]


def reads_well(text):
    words = re.sub(r'<a href="[^"]*"|<[^>]+>', " ", text)
    assert "—" not in words and "Hawai'i" not in words            # okina-lint:ignore
    for bad in (r"\bshadow\b", r"\bMID\b", r"\bstatic\b", r"\bTY ?\d", r"-0\.0\b", r"\bNone\b"):
        assert not re.search(bad, words), bad
    first = []
    for n in re.findall(r'href="#en(\d+)"', text):
        if n not in first:
            first.append(n)
    assert first == [str(i) for i in range(1, len(first) + 1)]


def test_a_plan_that_raises_money_and_misses_its_goal(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch, bill={"bill": "HB476", "year": 2026, "draft": "SD1"})
    plan["goal"] = {**plan["goal"], "amount": 84.0, "every_year": False, "missed": [["2028", 0.7]],
                    "alternative": {"meets": True, "figure": "10.8%", "plan": "a capital gains rate of 10.8%"}}
    plan["revenue"] = years(plan, [86.2, 83.3, 82.9, 84.1, 85.6])
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": 9.0, "pct_pay_less": 0.0, "pct_pay_more": 30.0})
    text, card = page_of(tmp_path, plan)
    reads_well(text)
    for words in ("What It Would Raise", "Who Would Pay", "What the Bill Would Change", "Filled in by Hawaiʻi",
                  "$84 million", "miss that figure in 2028 (by $0.7 million)", "10.8 percent would meet the goal",
                  "FILERS AT $1 MILLION OR MORE",
                  "billtype=HB&amp;billnumber=476&amp;year=2026", "the bill leaves it blank",
                  "Hawaiʻi residents only", "A LANGUAGE MODEL READ", "Endnotes"):
        assert words in text, words
    assert "ha-est__col-grid" in text and card["stat"] == "$84 million"
    assert "Preview, not published" not in text and "under review" not in text


def test_a_plan_that_costs_money(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch, goal=None, stress=None)
    plan["revenue"] = years(plan, [-9.5, -12.0, -13.0, -14.0, -15.0])
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": -1.0, "pct_pay_less": 40.0, "pct_pay_more": 0.0, "avg_bracket_change": -5.0})
    text, card = page_of(tmp_path, plan)
    reads_well(text)
    assert "What It Would Cost" in text and "Who Would Gain" in text and "ha-est__div-bar" in text
    assert "$13 million" in text and "lost" in text.lower() and "cases that vary" not in text
    assert "less revenue" in card["stat_label"]


def test_a_mixed_plan_with_credits(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch, under_review=True)
    plan["revenue"] = years(plan, [58.7, -15.3, -14.5, -13.7, -12.1])
    plan["credits"] = [{"year": y, "income_tax": 58.0, "credits": -0.0 if i == 0 else -73.5}
                       for i, y in enumerate(plan["years"])]
    plan["goal"] = {**plan["goal"], "amount": None, "missed": [], "opposite": ["2028", "2029"]}
    plan["stress"] = None
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": 9.0, "pct_pay_less": 0.0, "pct_pay_more": 30.0})
    text, _ = page_of(tmp_path, plan)
    reads_well(text)
    for words in ("What It Would Do to Revenue", "Income Tax by Income Class", "Income Tax and Tax Credits",
                  "add revenue in 2027", "would lose money in 2028 and 2029",
                  "An update to this estimate is under review.</strong> The figures below are from the model run of"):
        assert words in text, words
    assert text.index("under review") < text.index("<h1>")


def test_a_credits_only_plan_says_why_no_one_pays(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch, goal=None, stress=None)
    plan["revenue"] = years(plan, [-20.0] * 5)
    plan["credits"] = [{"year": y, "income_tax": 0.0, "credits": -20.0} for y in plan["years"]]
    for row in plan["distribution"]["rows"]:
        row.update({"total_bracket_$M": 0.0, "pct_pay_less": 0.0, "pct_pay_more": 0.0})
    text, _ = page_of(tmp_path, plan)
    reads_well(text)
    assert "changes only tax credits" in text and "Figure 2" not in text


def test_words_from_the_json_are_escaped(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch, title="<script>x</script>", intro='"><img src=x>', topic="<b>")
    plan["changes"] = [{"change": "<i>c</i>", "current": "<i>now</i> (HRS §1 <u>)", "plan": "<s>", "filled": False}]
    plan["not_modeled"], plan["assumed"] = ["<form>"], ["<input>"]
    text, _ = page_of(tmp_path, plan)
    for tag in ("<script", "<img src=x", "<b>", "<i>", "<u>", "<s>", "<form", "<input"):
        assert tag not in text, tag


def test_a_published_plan_joins_the_site(tmp_path, monkeypatch):
    plan = made_plan(tmp_path, monkeypatch)
    site = tmp_path / "site"
    shutil.copytree(REAL / "site", site)
    public._write(site / "data" / "gains-plan", public.public_files(plan))
    module = site_module()
    module.SITE, module.DATA = site, site / "data"
    module.build(out=site)
    home = (site / "index.html").read_text()
    assert home.index('href="capital-gains/"') < home.index('href="gains-plan/"') < home.index('id="tools"')
    assert f"{module.BASE_URL}gains-plan/" in (site / "sitemap.xml").read_text()
    assert (site / "assets" / "og" / "gains-plan.png").exists()
    for href in re.findall(r'href="(\.\./data/gains-plan/[^"]+)"', (site / "gains-plan" / "index.html").read_text()):
        assert (site / "gains-plan" / href).resolve().exists()


# --------------------------------------------------------------------------- preview


def test_preview_builds_elsewhere(tmp_path):
    run, out = report(tmp_path), tmp_path / "preview"
    assert main(["publish", "--public", str(run), "--preview", str(out)]) == 0
    assert "Preview, not published" in (out / "gains-plan" / "index.html").read_text()
    assert main(["publish", "--public", str(run), "--preview", str(out)]) == 0      # over itself
    assert not (REAL / "site" / "data" / "gains-plan").exists()


def test_preview_will_not_write_into_the_repo_or_a_full_folder(tmp_path, capsys):
    run = report(tmp_path)
    assert public.preview(run, REAL / "site") == 2
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "mine").write_text("x")
    assert public.preview(run, tmp_path / "full") == 2
    assert [p.name for p in (tmp_path / "full").iterdir()] == ["mine"]


@pytest.mark.parametrize("argv", [["--preview", "d", "x.run.json"], ["--public", "--restore", "d"],
                                  ["--public", "--preview", "d"], ["--public", "nowhere"]])
def test_usage(argv, capsys):
    assert main(["publish", *argv]) == 2
    assert "ERROR:" in capsys.readouterr().err


# --------------------------------------------------------------------------- git and gh


def git(where, *args):
    return subprocess.run(["git", "-C", str(where), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="session")
def template(tmp_path_factory):
    """A bare repository whose ``main`` holds this site and its build scripts."""
    home = tmp_path_factory.mktemp("origin")
    seed, bare = home / "seed", home / "bare.git"
    shutil.copytree(REAL / "site", seed / "site")
    shutil.copytree(REAL / "tests" / "simulator", seed / "tests" / "simulator")      # a page reads it
    raw = "packages/tax_modeler/src/tax_modeler/data/raw"                            # the Act 24 page reads these
    (seed / raw).mkdir(parents=True)
    for name in ("dotax_act24_estimate.csv", "dotax_act24_source.json"):
        shutil.copy2(REAL / raw / name, seed / raw / name)
    shutil.copytree(REAL / "scripts", seed / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (seed / ".gitignore").write_text("__pycache__/\n")
    env = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    git(seed, "init", "-q", "-b", "main")
    git(seed, "add", "-A")
    git(seed, *env, "commit", "-qm", "seed")
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(bare)], check=True)
    return bare


class Runner:
    """Real git and the real build; ``gh`` and the tests are only noted. ``on_main``: whether the model's
    commit is, since the repository here has no such commit."""

    def __init__(self, on_main=True):
        self.on_main = on_main
        self.calls: list[list[str]] = []

    def __call__(self, args, cwd):
        self.calls.append(args)
        if args[0] == "gh":
            return 0, "https://github.example/pr/7\n", ""
        if "pytest" in args:
            return 0, "", ""
        if args[:2] == ["git", "merge-base"]:
            return 0 if self.on_main else 1, "", ""
        if args[0] == "git":
            args = ["git", "-c", "commit.gpgsign=false", *args[1:]]
        return public.run_command(args, cwd)

    def body(self):
        call = [c for c in self.calls if c[0] == "gh"][-1]
        return call[call.index("--body") + 1]


@pytest.fixture
def repo(tmp_path, monkeypatch, template):
    origin, clone = tmp_path / "origin.git", tmp_path / "clone"
    shutil.copytree(template, origin)
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    monkeypatch.setattr(public, "REPO", clone)
    return origin, clone


def send(paths, fake, runner=None, dry_run=False):
    a = type("A", (), {"paths": [str(p) for p in paths], "hub": "https://hub.example", "dry_run": dry_run,
                       "restore": None, "public": True, "preview": None})()
    return publish.cmd_publish(a, fake.client(), states=lambda d: CURRENT_STATE, runner=runner or Runner())


def published(origin, ref, name="plan.json"):
    text = git(origin, "show", f"{ref}:site/data/gains-plan/{name}")
    return json.loads(text) if name.endswith(".json") else text


def merge(origin, branch="public-gains-plan"):
    git(origin, "update-ref", "refs/heads/main", f"refs/heads/{branch}")
    git(origin, "branch", "-D", branch)


def test_publish_then_update_then_review(tmp_path, capsys, repo):
    origin, clone = repo
    run, fake, runner = report(tmp_path), Hub(), Runner()
    fake.approve(run)
    assert send([run], fake, runner) == 0
    assert "pull request: https://github.example/pr/7" in capsys.readouterr().out
    plan = published(origin, "public-gains-plan")
    assert plan["approved_on"] == "2026-12-22" and not plan["under_review"] and plan["id"] in fake.rows
    assert published(origin, "public-gains-plan", "revenue_by_year.csv").startswith("tax_year,low,middle")
    changed = git(origin, "diff", "--name-only", "main", "public-gains-plan").split()
    assert "site/gains-plan/index.html" in changed and "site/index.html" in changed
    assert all(p.startswith("site/") for p in changed)
    body = runner.body()
    assert body.endswith("Merging puts this on the public site.") and "2026-12-22" in body and "A new page." in body
    assert git(clone, "branch", "--list", "public-*") == "" and len(git(clone, "worktree", "list").splitlines()) == 1
    assert not [c for c in runner.calls if "merge" in c]

    assert send([run], fake) == 1                               # the branch is still on origin
    assert "public-gains-plan is already there" in capsys.readouterr().out
    merge(origin)
    assert send([run], fake) == 0 and "a_plan: unchanged" in capsys.readouterr().out
    assert send([], fake) == 0 and "gains-plan: unchanged" in capsys.readouterr().out

    row = next(iter(fake.rows.values()))
    row["review"] = "changed"
    runner = Runner()
    assert send([], fake, runner) == 0
    assert published(origin, "public-gains-plan") == {**plan, "under_review": True}
    assert "Marked under review." in runner.body()
    merge(origin)
    assert send([], fake) == 0 and "already marked under review" in capsys.readouterr().out

    row["review"] = "approved"                                  # approved again, the same files
    assert send([], fake) == 0
    assert published(origin, "public-gains-plan")["under_review"] is False
    merge(origin)

    report(tmp_path, raise_=60.0)                               # a new setting is a new estimate
    assert do(run.parent) == 0
    capsys.readouterr()
    assert send([], fake) == 0 and "gains-plan: unchanged" in capsys.readouterr().out
    row["hash"] = "f" * 64                                      # a newer version, approved elsewhere
    assert send([], fake) == 1 and "no local report" in capsys.readouterr().out


def test_an_approved_change_opens_an_update(tmp_path, capsys, repo):
    origin, _ = repo
    run, fake = report(tmp_path), Hub()
    fake.approve(run)
    assert send([run], fake) == 0
    merge(origin)
    assert do(run.parent, scorer=scorer_of(mid=(11.0, 21.0, 31.0, 41.0, 51.0))) == 0
    fake.approve(run)
    runner = Runner()
    capsys.readouterr()
    assert send([], fake, runner) == 0, capsys.readouterr().out
    assert "Tax year 2027: $10.0 million to $11.0 million" in runner.body()
    assert published(origin, "public-gains-plan")["revenue"][0]["mid"] == 11.0


def test_dry_run_pushes_nothing(tmp_path, capsys, repo):
    origin, clone = repo
    run, fake, runner = report(tmp_path), Hub(), Runner()
    fake.approve(run)
    assert send([run], fake, runner, dry_run=True) == 0
    assert "would push public-gains-plan" in capsys.readouterr().out
    assert not [c for c in runner.calls if "push" in c or c[0] == "gh"]
    assert git(origin, "branch", "--list", "public-*") == "" == git(clone, "branch", "--list", "public-*")


def test_an_unapproved_report_touches_no_git(tmp_path, capsys, repo):
    run, fake, runner = report(tmp_path), Hub(), Runner()
    fake.approve(run, review="unreviewed")
    assert send([run], fake, runner) == 1 and not runner.calls
    assert "nobody's approval stands" in capsys.readouterr().out


def test_code_that_is_not_on_main_is_not_linked_to(tmp_path, capsys, repo):
    origin, _ = repo
    run, fake = report(tmp_path), Hub()
    fake.approve(run)
    assert send([run], fake, Runner(on_main=False)) == 1
    assert "not on origin/main" in capsys.readouterr().out
    assert git(origin, "branch", "--list", "public-*") == ""


def test_a_withdrawn_approval_is_marked_without_the_local_report(tmp_path, capsys, repo):
    origin, _ = repo
    run, fake = report(tmp_path), Hub()
    fake.approve(run)
    assert send([run], fake) == 0
    merge(origin)
    run.unlink()
    assert send([], fake) == 0 and "gains-plan: unchanged" in capsys.readouterr().out
    next(iter(fake.rows.values()))["review"] = "unreviewed"
    assert send([], fake) == 0
    assert published(origin, "public-gains-plan")["under_review"] is True


def test_an_existing_page_keeps_its_slug(tmp_path, capsys, repo):
    origin, _ = repo
    run, fake = report(tmp_path, settings={**SETTINGS, "slug": "capital-gains"}), Hub()
    fake.approve(run)
    assert send([run], fake) == 1
    assert "existing page uses the slug capital-gains" in capsys.readouterr().out
    assert git(origin, "branch", "--list", "public-*") == ""


def test_the_approval_date_is_a_date():
    assert public._approved_on({"approved_at": "2026-12-23T12:00:00+00:00"}) == dt.date(2026, 12, 23).isoformat()
    assert public._approved_on({"approved_at": None}) is None
