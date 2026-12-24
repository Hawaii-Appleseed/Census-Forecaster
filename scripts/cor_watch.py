"""Watch the Council on Revenues' page; put each new letter's estimates, and the state's Act 24 figure, in the repo.

    python scripts/cor_watch.py              # the weekday job on the Mac mini
    python scripts/cor_watch.py --dry-run    # everything but the pull requests; the worktrees stay to look at

Two independent steps, each decided only by comparing the state's pages with ``origin/main``, so a run that was missed or
failed is made up by the next one:

* letter: a new, revised or moved letter (``state_revenue.scripts.refresh_cor_acts``), with the same meeting's line-item
  forecasts and the revenue tracker;
* act24: the state's Act 24 total, or its split once the slides show it (``scripts/update_act24_state_estimate.py``),
  with the pages and the forecast document's comparison table.

A step with something to do works in a new worktree, runs the tests its files reach, opens a pull request and lands it
with ``scripts/land_pr.py``, which waits for the full suite. If that fails, the next runs start over from the current main:
three days running, then once a week. The pull request says what changed.

It exits 1 when something did not work, which the mini's job watchdog reports. It opens no issues: the ``cor-watch``
workflow (``scripts/cor_status.py``) checks from GitHub's side every weekday that main has what the state has posted, so
it also notices when this job is not running at all.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = "packages/state_revenue/src/state_revenue/data"
FUND, CURRENT, ESTIMATES = (f"{DATA}/{n}.csv" for n in ("cor_general_fund", "cor_act_current", "cor_act_estimates"))
RAW = "packages/tax_modeler/src/tax_modeler/data/raw"
SNAPSHOT = ("packages/state_revenue", f"{RAW}/dotax_act24_estimate.csv", f"{RAW}/dotax_act24_source.json",
            "scripts/update_act24_state_estimate.py")
CHANGES = (DATA, RAW, "site", "SB3125_CD1_FORECAST.md")
TESTS = ("tests/state_revenue", "tests/fiscal_notes", "tests/site", "tests/tax_modeler/scenarios/test_dotax_basis.py")
STATE = Path.home() / ".openclaw" / "state" / "cor-watch.json"
CHANGED, NEEDS_A_PERSON = 10, 11
READ = ("-m", "state_revenue.scripts.refresh_cor_acts")
ACT24 = ("scripts/update_act24_state_estimate.py",)
TRIES, WEEK = 3, 7 * 86400
WAITS = (300, 900, 1800, 3600)                   # seconds before asking again: a refusal (HTTP 429) has lasted 20 minutes


class Stopped(Exception):
    """A step failed; the text says which."""


def run(*cmd: str, cwd: Path = REPO, ok: tuple[int, ...] = (0,), what: str = "", env: dict | None = None,
        minutes: int = 20) -> subprocess.CompletedProcess:
    what = what or " ".join(cmd[:4])
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60 * minutes, env={**os.environ, **(env or {})})
    except subprocess.TimeoutExpired as e:
        raise Stopped(f"{what} took over {minutes} minutes") from e
    print(f"$ {' '.join(cmd)}\n{p.stdout[-4000:]}{p.stderr[-4000:]}", flush=True)
    if p.returncode not in ok:
        last = (p.stderr.strip() or p.stdout.strip() or "no output").splitlines()[-1]
        raise Stopped(f"{what} failed: {last[:300]}")
    return p


def use_newest() -> None:
    """Fast-forward the checkout this runs from, so a merged fix to these scripts is in use the same day, and start again if
    this file was in it. A checkout on another branch, or with edits in the way, is left alone: ``check`` and ``attempt``
    use origin/main's code and data either way."""
    mine = Path(__file__).read_bytes()
    try:
        run("git", "fetch", "-q", "origin")
        if run("git", "branch", "--show-current").stdout.strip() == "main":
            run("git", "merge", "-q", "--ff-only", "origin/main", what="updating this checkout")
    except Stopped as e:
        print(f"using this checkout as it is: {e}", flush=True)
    if Path(__file__).read_bytes() != mine:
        os.execv(sys.executable, [sys.executable, *sys.argv])


# ---- what there is to do -----------------------------------------------------

def check(base: str, args: tuple[str, ...], cache: Path) -> subprocess.CompletedProcess:
    """Run a step's ``--check`` on ``base``'s own code and data, whatever state the main checkout is in."""
    with tempfile.TemporaryDirectory(prefix="cor_watch_") as tmp:
        tar = subprocess.run(["git", "archive", base, *SNAPSHOT], cwd=REPO, check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as f:
            f.extractall(tmp, filter="data")
        for wait in (*WAITS, None):              # the state's server turns requests away now and then
            try:
                return run(sys.executable, *args, "--check", "--cache", str(cache), cwd=Path(tmp),
                           ok=(0, CHANGED, NEEDS_A_PERSON), what="checking the Council's page",
                           env={"PYTHONPATH": f"{tmp}/packages/state_revenue/src"})
            except Stopped:
                if wait is None:
                    raise
                time.sleep(wait)


def due(rec: dict, key: str, now: float) -> bool:
    """Whether to try ``key`` now: three runs, then weekly. A different change starts over."""
    return rec.get("key") != key or rec["tries"] < TRIES or now - rec["last"] >= WEEK


# ---- doing it ------------------------------------------------------------------

def rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def money(m: float) -> str:
    return f"{'−' if m < 0 else ''}${abs(m):,.1f} million"


def summary(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """What changed in the letters, in sentences; both hold the three CSVs' text by path."""
    old, new = rows(before[FUND]), rows(after[FUND])
    was, now = old[-1]["letter_date"], new[-1]["letter_date"]
    then = {r["fiscal_year"]: int(r["total_K"]) for r in old if r["letter_date"] == was}
    out = [f"General Fund, FY{r['fiscal_year']}: ${int(r['total_K']) / 1e6:,.2f} billion"
           + (f" (was ${then[r['fiscal_year']] / 1e6:,.2f} billion)" if r["fiscal_year"] in then else "")
           for r in new if r["letter_date"] == now and then.get(r["fiscal_year"]) != int(r["total_K"])][:3]

    def by_year(text: str) -> dict[tuple[str, str], dict[int, float]]:
        acts: dict[tuple[str, str], dict[int, float]] = {}
        for r in rows(text):
            acts.setdefault((r["act"], r["part"]), {})[int(r["fiscal_year"])] = float(r["amount_M"])
        return acts
    a, b = by_year(before[CURRENT]), by_year(after[CURRENT])
    for (act, part), years in b.items():
        name = act + (f", part {part}" if (act, "2") in b else "")
        if (act, part) not in a:
            out.append(f"New: {name}: {money(sum(years.values()))} over FY{min(years)} to FY{max(years)}")
            continue
        both = sorted(y for y in years if y in a[act, part] and abs(years[y] - a[act, part][y]) > 0.05)
        if both:
            out.append(f"Changed: {name}: {money(sum(a[act, part][y] for y in both))} to "
                       f"{money(sum(years[y] for y in both))} over the years that moved (FY{both[0]} to FY{both[-1]})")
    unread = [r["act"] for r in rows(after[ESTIMATES]) if r["letter_date"] == now and r["review"]] if now != was else []
    if unread:
        out.append(f"Wording this could not read, left without a number: {', '.join(unread)}")
    return out


def tree_python(tree: Path, *args: str, **kw) -> subprocess.CompletedProcess:
    return run("uv", "run", "--no-sync", "python", *args, cwd=tree, **kw)


def letter(tree: Path, cache: Path) -> list[str]:
    before = {p: (tree / p).read_text(encoding="utf-8") for p in (FUND, CURRENT, ESTIMATES)}
    done = tree_python(tree, *READ, "--cache", str(cache), ok=(CHANGED,), what="reading the letters")
    lines = [x.removeprefix("CHANGE ") for x in done.stdout.splitlines() if x.startswith("CHANGE ")]
    lines += summary(before, {p: (tree / p).read_text(encoding="utf-8") for p in before})
    try:                                         # other files on another schedule: they must not hold a letter back
        tree_python(tree, "-m", "state_revenue.scripts.refresh_cor_forecasts", "--if-new", what="reading the line items")
    except Stopped as e:
        run("git", "checkout", "--", f"{DATA}/cor_line_forecasts.json", cwd=tree)
        lines.append(f"The line-item forecasts are left for the monthly refresh: {e}")
    tree_python(tree, "-m", "state_revenue.tracker", "--write", "site/data/revenue-tracker", what="updating the tracker")
    return lines


def act24(tree: Path, cache: Path) -> list[str]:
    done = tree_python(tree, *ACT24, "--cache", str(cache), ok=(CHANGED,), what="updating Act 24")
    tree_python(tree, "scripts/render_results.py", "--state", what="updating the comparison table")
    return [done.stdout.strip().splitlines()[-1].removeprefix("UPDATED: ")]


STEPS = {"letter": (READ, letter, "Council on Revenues: new or changed letter"),
         "act24": (ACT24, act24, "Act 24: the state's new estimate")}


def new_branch(kind: str) -> str:
    taken = run("git", "ls-remote", "--heads", "origin", "cor-*").stdout + run("git", "branch", "--list", "cor-*").stdout
    name = f"cor-{kind}-{time.strftime('%Y-%m-%d')}"
    return next(b for b in (name, *(f"{name}-{n}" for n in range(2, 99))) if not re.search(rf"[/ ]{b}$", taken, re.M))


def clear_last_try(rec: dict) -> None:
    """Close the pull request of a try that did not land, and remove its worktree unless it has uncommitted changes (someone
    may be fixing it there); the new try starts from today's main."""
    if rec.get("pr"):
        run("gh", "pr", "close", rec["pr"], "--comment", "Replaced: scripts/cor_watch.py is starting over from the current "
            "main.", ok=(0, 1), what="closing the last try")
    tree = Path(rec.get("tree") or "/nonexistent")
    if tree.is_dir() and tree.parent == REPO.parent and tree.name.startswith("Census-Forecaster-cor-"):
        run("git", "worktree", "remove", str(tree), ok=(0, 128), what="removing the last try")


def attempt(kind: str, base: str, dry_run: bool, cache: Path, rec: dict, save) -> str:
    """Do the step in a new worktree and land it; returns the branch."""
    _, work, title = STEPS[kind]
    branch = new_branch(kind)
    tree = REPO.parent / f"Census-Forecaster-{branch}"
    rec |= {"tree": str(tree), "pr": ""}
    save()
    run(sys.executable, "scripts/new_worktree.py", branch, "--base", base, "--path", str(tree), what="making a worktree",
        minutes=40)
    lines = work(tree, cache)
    tree_python(tree, "scripts/build_site.py", what="building the pages")
    run("uv", "run", "--no-sync", "pytest", "-q", *TESTS, cwd=tree, what="the tests", env={"CF_SKIP_GUARD": "1"}, minutes=40)
    run("git", "add", "--", *CHANGES, cwd=tree)
    run("git", "commit", "-q", "-m", title + "\n\n" + "\n".join(lines), cwd=tree, what="committing")
    print(f"{title}\n" + "\n".join(f"- {x}" for x in lines), flush=True)
    if dry_run:
        return branch
    run("git", "push", "-u", "origin", branch, cwd=tree, what="pushing the branch")
    body = "\n".join(f"- {x}" for x in lines) + "\n\nMade by `scripts/cor_watch.py` from the Council on Revenues' page."
    rec["pr"] = run("gh", "pr", "create", "--head", branch, "--title", title, "--body", body, cwd=tree,
                    what="opening the pull request").stdout.strip().splitlines()[-1].rsplit("/", 1)[-1]
    save()
    run(sys.executable, "scripts/land_pr.py", rec["pr"], what=f"landing #{rec['pr']}", minutes=180)
    return branch


def step(kind: str, base: str, dry_run: bool, cache: Path, state: dict) -> str:
    """Bring ``base`` up to date for one step; returns the base the next step should use."""
    p = check(base, STEPS[kind][0], cache)
    if p.returncode != CHANGED:                  # nothing to do, or a person's call: cor_status.py raises that one
        return base
    key = hashlib.sha256("\n".join(x for x in p.stdout.splitlines() if x.startswith(("CHANGE", "UPDATED"))).encode()
                         ).hexdigest()[:16]
    rec, now = state.setdefault(kind, {}), time.time()
    if not due(rec, key, now):
        raise Stopped(f"{rec['tries']} tries failed; the next is a week after the last")

    def save() -> None:
        if not dry_run:
            STATE.write_text(json.dumps(state, indent=1))
    if not dry_run:
        clear_last_try(rec)
    rec.update({"key": key, "tries": rec["tries"] + 1 if rec.get("key") == key else 1, "last": now})
    branch = attempt(kind, base, dry_run, cache, rec, save)
    if dry_run:
        return branch
    state.pop(kind)
    save()
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="open no pull request; the worktrees stay to look at")
    ap.add_argument("--base", default="origin/main")
    args = ap.parse_args(argv)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    print(f"---- {time.strftime('%Y-%m-%d %H:%M')}", flush=True)
    failed, base = 0, args.base
    with STATE.with_suffix(".lock").open("w") as lock, tempfile.TemporaryDirectory(prefix="cor_watch_") as cache:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another run is still going")
            return 0
        try:
            state = json.loads(STATE.read_text())
        except (OSError, ValueError):
            state = {}
        for kind in STEPS:
            try:
                run("git", "fetch", "-q", "origin")
                base = step(kind, base, args.dry_run, Path(cache), state)
            except (Stopped, subprocess.CalledProcessError, OSError) as e:
                print(f"STOPPED {kind}: {e}", flush=True)
                failed = 1
    return failed


if __name__ == "__main__":
    use_newest()
    sys.exit(main())
