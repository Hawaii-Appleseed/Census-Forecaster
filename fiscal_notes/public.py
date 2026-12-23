"""``publish --public``: an estimate approved on the staff hub becomes a page on the public estimates site.

The site is built from committed ``site/data/<slug>/``. ``plan.json`` there is an ALLOWLIST, built field by
field in :func:`plan_data`: nothing is copied and then trimmed. It reaches ``main`` only through a pull
request a person merges; this command never merges. ``--preview`` builds the page on this machine, with no hub.
Nothing here calls a language model.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import functools
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from fiscal_notes import ask, freshness, hub, publish, refresh
from fiscal_notes import report as rp
from fiscal_notes.score import REPO, runs_dir

#: Written by a person, beside the run file. ``card`` may stay empty.
SETTINGS = ("slug", "title", "topic", "intro", "card")
_SLUG = re.compile(r"[a-z0-9-]{3,60}")
_RESERVED = {"assets", "data"}
_PREVIEW_MARK = ".plan-preview"
_ROW_FIELDS = ("group", "filer_count", "avg_baseline_tax", "avg_reform_tax", "avg_bracket_change",
               "total_bracket_$M", "pct_pay_more", "pct_pay_less")
MERGE_LINE = "Merging puts this on the public site."


class Refused(Exception):
    """One estimate that is left alone; each argument is one line."""


class Failed(Exception):
    """A git, build or ``gh`` step that did not work."""


# --------------------------------------------------------------------------- the person's settings


def settings_path(run_path: Path) -> Path:
    return refresh._page(run_path, "public.json")


def load_settings(run_path: Path) -> dict:
    """The settings, or a template written for the person to fill in (then :class:`Refused`)."""
    path = settings_path(run_path)
    if not path.exists():
        path.write_text(json.dumps(dict.fromkeys(SETTINGS, ""), indent=2) + "\n", encoding="utf-8")
        raise Refused(f"wrote a template, {path}; fill it in (card may stay empty) and run this again")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        found = {k: " ".join(str(data.get(k) or "").split()) for k in SETTINGS}
    except (OSError, ValueError, AttributeError) as e:
        raise Refused(f"cannot read {path.name} ({e})") from e
    if empty := [k for k in SETTINGS if k != "card" and not found[k]]:
        raise Refused(f"{path.name} has no value for: {', '.join(empty)}")
    if not _SLUG.fullmatch(found["slug"]):
        raise Refused(f"{path.name}: slug must be 3 to 60 of a-z, 0-9 and -")
    found["card"] = found["card"] or found["intro"]
    return found


def slug_problem(site: Path, slug: str, ident: str) -> str | None:
    """Why ``slug`` cannot hold this estimate on the site in ``site``."""
    if slug in _RESERVED:
        return f"the slug {slug} is used by the site itself"
    for path in sorted((site / "data").glob("*/plan.json")):
        held = json.loads(path.read_text(encoding="utf-8")).get("id")
        if path.parent.name == slug and held != ident:
            return f"another estimate holds the slug {slug}"
        if path.parent.name != slug and held == ident:
            return f"this estimate is already published as {path.parent.name}"
    ours = (site / "data" / slug / "plan.json").exists()
    if not ours and ((site / slug).exists() or (site / "data" / slug).exists()):
        return f"an existing page uses the slug {slug}"
    return None


# --------------------------------------------------------------------------- the report's files


@dataclass
class Report:
    """One complete report whose saved parts make its page."""

    run_path: Path
    run: dict
    body: dict          # publish.build_body's
    score: dict
    made: dict          # <name>.parts.json
    spec: dict


def read_report(run_path: Path, run: dict) -> Report:
    try:
        body = publish.build_body(run_path, run)
    except publish.NotSent as e:
        raise Refused(str(e)) from e
    score = body["score"]
    if score is None:
        raise Refused("there is no score")
    try:
        made = json.loads(refresh._page(run_path, "parts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused("run `refresh` first (there is no readable parts file)") from e
    try:
        page = rp.render_report(made["translation"], score, goal=made["goal"], stress=made["stress"],
                                link=made["link"])
        spec = yaml.safe_load(refresh._page(run_path, "spec.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as e:
        raise Refused("run `refresh` first (the saved parts do not make a report)") from e
    if page != body["html"]:
        raise Refused("run `refresh` first (the saved parts do not make this report page)")
    return Report(run_path, run, body, score, made, spec)


# --------------------------------------------------------------------------- what is public


def _words(text: object) -> str:
    """One line in the site's spelling, without the model's shorthand or em dashes."""
    text = " ".join(str(text).split())
    text = re.sub(r"\bTY ?(\d{4})", r"tax year \1", text)
    text = re.sub(r"Hawai['‘’`]i", "Hawaiʻi", text)
    return re.sub(r"\s*—\s*", ", ", text)


def _goal(goal: dict | None) -> dict | None:
    if not goal or (goal["setting"] is None and not goal["opposite"]):
        return None
    alt = goal["alternative"]
    text = {k: None if goal[k] is None else _words(goal[k]) for k in ("name", "figure", "plan")}
    return {"amount": goal["amount"], "every_year": bool(goal["every_year"]), **text,
            "missed": [[str(y), float(v)] for y, v in goal["missed"]],
            "opposite": [str(y) for y in goal["opposite"]],
            "alternative": None if not alt else {"meets": alt["setting"] is not None,
                                                 "figure": _words(alt["figure"]), "plan": _words(alt["plan"])}}


def _stress(goal: dict | None, stress: list[dict] | None) -> dict | None:
    if not stress or not goal or goal["amount"] is None:
        return None
    values = [r["raises_$M"] for r in stress]
    return {"reached": sum(v >= goal["amount"] for v in values), "of": len(values),
            "lowest": min(values), "highest": max(values)}


def plan_data(report: Report, settings: dict, *, approved_on: str | None) -> dict:
    """``plan.json``. Every value is named here; nothing else of the report gets out."""
    score, made, body = report.score, report.made, report.body
    years = [y for y in score["years"] if y >= score["first_year"]]
    total, prov, bill = score["total"], score.get("provenance", {}), body["bill"]
    credits = score["credits"]
    spec = ask.plain_spec({**report.spec, "name": settings["slug"], "label": settings["title"][:200]})
    goal = made["goal"]
    out = {
        "id": body["id"], "hash": body["hash"], "approved_on": approved_on,
        **{k: _words(settings[k]) for k in SETTINGS},
        "bill": None if bill is None else {k: bill[k] for k in ("bill", "year", "draft")},
        "run_date": report.run["date"],
        "model_commit": prov.get("model_git_sha"),
        "population_commit": prov.get("population_git_sha"),
        "population_date": (prov.get("population_created_at") or "")[:10] or None,
        "years": years,
        "revenue": [{"year": y, **{k: total.get(k, {}).get(str(y)) for k in ("low", "mid", "high", "static_mid")}}
                    for y in years],
        "credits": None if not credits else [
            {"year": y, "income_tax": score["income_tax"]["mid"][str(y)], "credits": credits["total"][str(y)]}
            for y in years],
        "distribution": {"year": score["distribution"]["year"],
                         "rows": [{k: r[k] for k in _ROW_FIELDS} for r in score["distribution"]["income_class"]]},
        "changes": [{"change": _words(c["change"]), "current": _words(c["current"]), "plan": _words(c["plan"]),
                     "filled": bool(c.get("filled"))} for c in rp.change_table(made["translation"], score)],
        "goal": _goal(goal),
        "stress": _stress(goal, made["stress"]),
        "not_modeled": [_words(x["summary"]) for x in made["translation"].get("not_modeled", [])],
        "assumed": [_words(a) for a in made["translation"].get("assumed", [])],
        "link": ask.simulator_link(spec),
        "under_review": False,
    }
    # only where the score has the field, so a plan scored before it is published as it was
    if credits and "by_fifth" in credits:
        out["credits_by_fifth"] = _by_fifth(credits["by_fifth"])
    return out


def _by_fifth(split: dict | None) -> dict | None:
    """The credits by household fifth, field by field. A positive ``gain`` means households get more; the
    revenue figures elsewhere in ``plan.json`` have the other sign."""
    if not split:
        return None
    return {"year": split["year"],
            "rows": [{"group": r["group"], "households": r["households"], "income_lo": r["income_lo"],
                      "income_hi": r["income_hi"], "eitc_gain_$M": r["eitc_$M"],
                      "food_excise_gain_$M": r["food_excise_$M"], "total_gain_$M": r["total_$M"],
                      "average_gain": r["average"]} for r in split["rows"]]}


def _csv(header: list[str], rows: list[list]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def public_files(plan: dict) -> dict[str, str]:
    """The files of ``site/data/<slug>/``. Raises :class:`Refused` if one names this machine."""
    credits = plan["credits"]
    header = ["tax_year", "low", "middle", "high", "before_response"]
    rows = [[r["year"], r["low"], r["mid"], r["high"], r["static_mid"]] for r in plan["revenue"]]
    if credits:
        header += ["middle_income_tax", "middle_tax_credits"]
        rows = [[*r, c["income_tax"], c["credits"]] for r, c in zip(rows, credits, strict=True)]
    classes = ["income_class", "filers", "average_tax_now", "average_tax_plan", "average_change",
               "total_change_millions", "percent_paying_more", "percent_paying_less"]
    files = {
        "plan.json": json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "revenue_by_year.csv": _csv(header, rows),
        "distribution.csv": _csv(classes, [[r[k] for k in _ROW_FIELDS] for r in plan["distribution"]["rows"]]),
    }
    if split := plan.get("credits_by_fifth"):
        fifth = ("group", "households", "income_lo", "income_hi", "eitc_gain_$M", "food_excise_gain_$M",
                 "total_gain_$M", "average_gain")
        files["credits_by_fifth.csv"] = _csv(
            ["tax_year", "household_fifth", "households", "income_from", "income_to", "eitc_gain_millions",
             "food_excise_gain_millions", "total_gain_millions", "average_gain_per_household"],
            [[split["year"], *(r[k] for k in fifth)] for r in split["rows"]])
    if found := publish._private(files):
        raise Refused(f"a machine path or user name is in: {', '.join(found)}")
    return files


def _write(folder: Path, files: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- preview


def _build_site(site: Path) -> None:
    """This checkout's ``build_site.py``, pointed at the copy in ``site``."""
    name = "build_site_preview"
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.SITE, module.DATA = site, site / "data"
    module.build(out=site)


def preview(run_path: Path, out: Path) -> int:
    out = out.resolve()
    if out.is_relative_to(REPO.resolve()) or REPO.resolve().is_relative_to(out):
        print(f"ERROR: {out} is in the repository; give a folder outside it", file=sys.stderr)
        return ask.EXIT_USAGE
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / _PREVIEW_MARK).exists())):
        print(f"ERROR: {out} is not empty and is not an earlier preview", file=sys.stderr)
        return ask.EXIT_USAGE
    settings = load_settings(run_path)
    report = read_report(run_path, refresh.load_run(run_path))
    if problem := slug_problem(REPO / "site", settings["slug"], report.body["id"]):
        raise Refused(problem)
    plan = plan_data(report, settings, approved_on=None)
    files = public_files({**plan, "preview": True})
    if (out / _PREVIEW_MARK).exists():
        shutil.rmtree(out / "data", ignore_errors=True)      # copies this command made
    shutil.copytree(REPO / "site", out, dirs_exist_ok=True)
    (out / _PREVIEW_MARK).write_text("made by `publish --public --preview`\n", encoding="utf-8")
    _write(out / "data" / settings["slug"], files)
    _build_site(out)
    print(f"Preview, not published: {out / settings['slug'] / 'index.html'}")
    return 0


# --------------------------------------------------------------------------- the gate


def hub_rows(client: hub.HubClient) -> dict[str, dict]:
    rows = publish._listing(client)
    if any("review" not in r for r in rows):
        raise hub.HubError("the hub's list has no `review`; the staff hub needs its update before this can run")
    return {r["id"]: r for r in rows if isinstance(r.get("id"), str)}


def _approved_on(row: dict) -> str | None:
    """The approval's date in Honolulu."""
    try:
        when = dt.datetime.fromisoformat(str(row.get("approved_at")).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (when.astimezone(ZoneInfo("Pacific/Honolulu")) if when.tzinfo else when).date().isoformat()


def gate(run_path: Path, have: dict[str, dict], states: Callable) -> tuple[Report, str]:
    """The report and its approval date, or :class:`Refused` with every reason."""
    try:
        run = refresh.load_run(run_path)
        ident = publish.estimate_id(run)
        why = refresh.reasons(run_path, run, states(refresh._population(run)))
    except (refresh.Unbuildable, KeyError, TypeError, ValueError, AttributeError) as e:
        raise Refused(refresh._plain(str(e))) from e
    report = None
    try:
        report = read_report(run_path, run)
        if report.score.get("provenance", {}).get("model_tree_dirty") is not False:
            why.append("the score was made with uncommitted model code")
    except Refused as e:
        why += e.args
    row, approved_on = have.get(ident), None
    if row is None:
        why.append("it is not on the staff hub; run `publish` first")
    else:
        if row.get("status") != "current":
            why.append("the staff hub has it marked out of date")
        if row.get("review") != "approved":
            why.append("nobody's approval stands on the staff hub")
        elif (approved_on := _approved_on(row)) is None:
            why.append("the staff hub gave no approval date")
        if report and row.get("hash") != report.body["hash"]:
            why.append("the staff hub's copy is not these files; run `publish`, then have it approved")
    if why:
        raise Refused(*why)
    return report, approved_on


# --------------------------------------------------------------------------- git and gh


def run_command(args: list[str], cwd: Path) -> tuple[int, str, str]:
    """The one way out to git, gh and the worktree's build and tests."""
    try:
        done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", str(e)
    return done.returncode, done.stdout, done.stderr


def _must(runner: Callable, args: list[str], cwd: Path) -> str:
    code, out, err = runner(args, cwd)
    if code:
        said = [ln for ln in (err.strip() or out.strip()).splitlines() if ln.strip()]
        shown = " ".join(a for a in args[:4] if a != sys.executable)
        raise Failed(f"`{shown}` failed: {said[-1] if said else f'exit {code}'}")
    return out


def published_plans(runner: Callable) -> dict[str, dict]:
    """Every ``plan.json`` on ``origin/main``, by slug. Fetches first."""
    _must(runner, ["git", "fetch", "origin", "main"], REPO)
    names = _must(runner, ["git", "ls-tree", "-r", "--name-only", "origin/main", "--", "site/data"], REPO)
    out = {}
    for name in names.splitlines():
        if re.fullmatch(r"site/data/[^/]+/plan\.json", name):
            out[name.split("/")[2]] = json.loads(_must(runner, ["git", "show", f"origin/main:{name}"], REPO))
    return out


@contextlib.contextmanager
def worktree(runner: Callable, slug: str):
    """A temporary worktree of ``origin/main`` on a new branch ``public-<slug>``. Both go afterwards: a
    pushed branch lives on at ``origin``."""
    branch = f"public-{slug}"
    local = runner(["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], REPO)[0] == 0
    if local or _must(runner, ["git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}"], REPO).strip():
        raise Refused(f"the branch {branch} is already there; merge or delete it first")
    with tempfile.TemporaryDirectory(prefix="public-estimate-") as tmp:
        tree = Path(tmp) / "tree"
        _must(runner, ["git", "worktree", "add", "-b", branch, str(tree), "origin/main"], REPO)
        try:
            yield tree
        finally:
            runner(["git", "worktree", "remove", "--force", str(tree)], REPO)
            runner(["git", "branch", "-D", branch], REPO)


def pull_request(runner: Callable, slug: str, files: dict[str, str], title: str, body: str, *,
                 dry_run: bool) -> str:
    """Write the data on a branch, build, test, commit, push and open the pull request. Never merges."""
    branch = f"public-{slug}"
    with worktree(runner, slug) as tree:
        ident = json.loads(files["plan.json"])["id"]
        if problem := slug_problem(tree / "site", slug, ident):
            raise Refused(problem)
        _write(tree / "site" / "data" / slug, files)
        if not json.loads(files["plan.json"]).get("credits_by_fifth"):
            (tree / "site" / "data" / slug / "credits_by_fifth.csv").unlink(missing_ok=True)
        _must(runner, [sys.executable, "scripts/build_site.py"], tree)
        if not (tree / "site" / slug / "index.html").exists():
            raise Failed("origin/main's build_site.py does not build plan pages yet; merge that first")
        _must(runner, [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/site"], tree)
        _must(runner, ["git", "add", "site"], tree)
        _must(runner, ["git", "commit", "-m", title], tree)
        if dry_run:
            return f"DRY RUN, nothing pushed: would push {branch} and open a pull request, {title!r}:\n{body}"
        _must(runner, ["git", "push", "-u", "origin", branch], tree)
        try:
            out = _must(runner, ["gh", "pr", "create", "--base", "main", "--head", branch, "--title", title,
                                 "--body", body], tree)
        except Failed as e:
            raise Failed(f"{e}; {branch} is pushed, so open the pull request by hand") from e
    return f"pull request: {out.strip().splitlines()[-1] if out.strip() else branch}"


# --------------------------------------------------------------------------- the pull request's words


def _figures(plan: dict) -> dict[str, str]:
    def money(values: list) -> str:
        if not values or None in values:
            return "none"
        v = sum(values) / len(values)
        return f"{'-' if round(v, 1) < 0 else ''}${abs(v):,.1f} million"

    out = {f"Yearly average, {name} scenario": money([r[key] for r in plan["revenue"]])
           for name, key in (("middle", "mid"), ("lower", "low"), ("higher", "high"))}
    out |= {f"Tax year {r['year']}": money([r["mid"]]) for r in plan["revenue"]}
    goal, stress = plan["goal"], plan["stress"]
    if goal and goal["figure"]:
        out["Figure we filled in"] = goal["figure"]
    if goal and goal["missed"]:
        out["Years short of the goal"] = ", ".join(y for y, _ in goal["missed"])
    if stress:
        out["Stress cases that reach the goal"] = f"{stress['reached']} of {stress['of']}"
    return out


def pr_body(old: dict | None, new: dict) -> str:
    before, after = {} if old is None else _figures(old), _figures(new)
    lines = ["| Figure | Published now | This change |", "|---|---|---|"]
    lines += [f"| {k} | {before.get(k, 'none')} | {after.get(k, 'none')} |" for k in {**before, **after}]
    if old is None:
        changed = ["A new page."]
    else:
        changed = [f"{k}: {before.get(k, 'none')} to {after.get(k, 'none')}"
                   for k in {**before, **after} if before.get(k) != after.get(k)]
        changed += [f"The {k} was rewritten." for k in ("title", "topic", "intro", "card") if old[k] != new[k]]
        if old.get("under_review") != new["under_review"]:
            changed.append("Marked under review." if new["under_review"] else "No longer marked under review.")
        changed = changed or ["No figure shown here moved; the data behind the page did."]
    if new["under_review"]:
        approval = ("The approval of this estimate does not stand on the staff hub. The figures stay; the page "
                    "says an update is under review.")
    else:
        approval = f"Approved on the staff hub on {new['approved_on']}."
    return "\n".join([approval, "", *lines, "", "What changed:", *(f"- {c}" for c in changed), "", MERGE_LINE])


# --------------------------------------------------------------------------- the command


def publish_plan(runner: Callable, report: Report, settings: dict, approved_on: str,
                 published: dict[str, dict], *, dry_run: bool) -> str:
    slug = settings["slug"]
    plan = plan_data(report, settings, approved_on=approved_on)
    old = published.get(slug)
    if old and old.get("id") == plan["id"] and {**old, "approved_on": None} == {**plan, "approved_on": None}:
        return "unchanged"
    if held := [s for s, p in published.items() if p.get("id") == plan["id"] and s != slug]:
        raise Refused(f"this estimate is already published as {held[0]}")
    commit = plan["model_commit"] or ""
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit) or runner(
            ["git", "merge-base", "--is-ancestor", commit, "origin/main"], REPO)[0]:
        raise Refused("the model code it was scored with is not on origin/main, so the page's link to it would be "
                      "dead; run `refresh` from an up-to-date main, then `publish`")
    words = "Publish" if old is None else "Update"
    return pull_request(runner, slug, public_files(plan), f"{words} estimate: {plan['title']}",
                        pr_body(old, plan), dry_run=dry_run)


def _mark_under_review(runner: Callable, slug: str, old: dict, *, dry_run: bool) -> str:
    new = {**old, "under_review": True}
    files = {"plan.json": json.dumps(new, indent=2, ensure_ascii=False) + "\n"}
    return pull_request(runner, slug, files, f"Mark under review: {old['title']}", pr_body(old, new),
                        dry_run=dry_run)


def update_published(runner: Callable, client: hub.HubClient, states: Callable, *, dry_run: bool) -> int:
    """For each plan on ``origin/main``: an update, a note that one is under review, or nothing."""
    published = published_plans(runner)
    if not published:
        print("No plan is published on origin/main.")
        return 0
    local: dict[str, Path] = {}
    for _, path in sorted(refresh.find([runs_dir() / "fiscal_notes" / "ask"])[0]):
        with contextlib.suppress(refresh.Unbuildable, KeyError, TypeError, ValueError):
            local.setdefault(publish.estimate_id(refresh.load_run(path)), path)
    have = hub_rows(client)
    failed = 0
    for slug, old in sorted(published.items()):
        try:
            row = have.get(old["id"])
            if not (row and row.get("status") == "current" and row.get("review") == "approved"):
                said = ("unchanged: already marked under review" if old["under_review"]
                        else _mark_under_review(runner, slug, old, dry_run=dry_run))
            elif row.get("hash") == old["hash"] and not old["under_review"]:
                said = "unchanged"
            elif old["id"] not in local:
                raise Refused("a newer version is approved, and no local report has this estimate; "
                              "`publish --restore` brings it back")
            else:
                run_path = local[old["id"]]
                report, approved_on = gate(run_path, have, states)
                settings = load_settings(run_path)
                if settings["slug"] != slug:
                    raise Refused(f"its settings name the slug {settings['slug']}, and it is published as {slug}")
                said = publish_plan(runner, report, settings, approved_on, published, dry_run=dry_run)
        except (Refused, Failed) as e:
            failed += 1
            for line in e.args:
                print(f"{slug}: not updated: {line}")
            continue
        print(f"{slug}: {said}", flush=True)
    return 1 if failed else 0


def _publish_paths(runs: list, orphans: list, runner: Callable, client: hub.HubClient, states: Callable, *,
                   dry_run: bool) -> int:
    failed, ready = 0, []
    for name, path in sorted(runs):
        try:
            load_settings(path)      # the template first: it needs no hub
            ready.append((name, path))
        except Refused as e:
            failed += 1
            print(f"{name}: not published: {e}")
    for name, _ in orphans:
        failed += 1
        print(f"{name}: not published: it has no run file; run `confirm` again")
    if ready:
        have = hub_rows(client)
        published = None
        for name, path in ready:
            try:
                report, approved_on = gate(path, have, states)
                published = published_plans(runner) if published is None else published
                said = publish_plan(runner, report, load_settings(path), approved_on, published,
                                    dry_run=dry_run)
            except (Refused, Failed) as e:
                failed += 1
                for line in e.args:
                    print(f"{name}: not published: {line}")
                continue
            print(f"{name}: {said}", flush=True)
    return 1 if failed else 0


def cmd_public(args, client: hub.HubClient | None = None, *, states: Callable | None = None,
               runner: Callable | None = None) -> int:
    target = getattr(args, "preview", None)
    usage = None
    if not args.public:
        usage = "--preview goes with --public"
    elif args.restore:
        usage = "--public cannot go with --restore"
    elif target and len(args.paths) != 1:
        usage = "--preview takes one PATH"
    for root in map(Path, args.paths):
        if not usage and not (root.is_dir() or (root.is_file() and root.name.endswith(".run.json"))):
            usage = f"{root} is not a directory or a .run.json file"
    if usage:
        print(f"ERROR: {usage}", file=sys.stderr)
        return ask.EXIT_USAGE
    runs, orphans = refresh.find([Path(p) for p in args.paths]) if args.paths else ([], [])
    states = functools.cache(states or freshness.population_state)
    runner = runner or run_command
    if target:
        if len(runs) != 1:
            print(f"ERROR: --preview takes one report, and there are {len(runs)} under {args.paths[0]}; "
                  "name one .run.json file", file=sys.stderr)
            return ask.EXIT_USAGE
        try:
            return preview(runs[0][1], Path(target))
        except refresh.Unbuildable as e:
            print(f"{runs[0][0]}: no preview: {e}")
        except Refused as e:
            for line in e.args:
                print(f"{runs[0][0]}: no preview: {line}")
        return 1
    if args.paths and not runs and not orphans:
        print(f"No reports under {', '.join(args.paths)}.")
        return 0
    try:
        client = client or hub.HubClient(args.hub or hub.DEFAULT_HUB, route=publish.ROUTE)
        if args.paths:
            return _publish_paths(runs, orphans, runner, client, states, dry_run=args.dry_run)
        return update_published(runner, client, states, dry_run=args.dry_run)
    except hub.HubError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except Failed as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
