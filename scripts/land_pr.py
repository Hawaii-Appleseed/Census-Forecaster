"""Merge a PR, wait for the site to deploy, check the live pages, clean up.

    python scripts/land_pr.py <number>              # merge (if open), verify, clean up
    python scripts/land_pr.py <number> --no-merge   # already merged: verify and clean up

1. Merge. Waits for the PR's checks first (``gh pr checks --watch``) and stops if
   one fails. Right after a push GitHub can report no checks at all, which
   ``--watch`` treats as a failure, so it first waits for them to appear. Jobs that
   ``need`` another (the tests need smoke) are only created when it finishes, so
   ``--watch`` can exit on "all passed" before they exist; it looks again after a
   pause and keeps watching until no check is pending. Uses a merge commit, as the repo does; ``gh pr merge`` dies
   intermittently with a GraphQL error, so it falls back to the REST endpoint.
2. Deploy. Pages deploys only after the tests pass on main (``pages.yml`` runs on
   ``tests`` completing), so when the PR changed ``site/**`` this watches the tests
   on the merge commit, then the Pages run they start. ``main-health.yml`` re-runs
   a first failure once; this waits for that re-run, and for the Pages run that
   follows it rather than the one the failed attempt started.
3. Verify. Fetches every changed ``site/`` file from the live site and compares
   it byte for byte with the merge commit, then checks that the live simulator
   population's ``web_format_version`` matches the live ``kernel.js``.
4. Clean up. Removes the PR branch's worktree (only if it has no uncommitted
   changes) and deletes the local branch, working from the main checkout so this
   also succeeds when run from inside that worktree. Then removes every other
   worktree whose branch is merged and clean (``scripts/prune_worktrees.py``).
   The remote branch is left to GitHub's "Automatically delete head branches"
   setting.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GH_REPO = "Hawaii-Appleseed/Census-Forecaster"
LIVE = "https://hawaii-appleseed.github.io/Census-Forecaster/"


def _run(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=REPO, check=check, capture_output=True, text=True)


def _pr(number: int) -> dict:
    return json.loads(_run("gh", "pr", "view", str(number), "--repo", GH_REPO, "--json",
                           "state,headRefName,mergeCommit").stdout)


def _pr_files(number: int) -> list[str]:
    """Every file the PR changes. ``gh pr view --json files`` stops at 100, so on a big PR the
    ``site/`` files can be missing from it and the deploy check is silently skipped; the REST
    endpoint is paged, and ``--paginate`` reads every page."""
    out = _run("gh", "api", "--paginate", f"repos/{GH_REPO}/pulls/{number}/files",
               "--jq", ".[].filename").stdout
    return out.splitlines()


def _checks(number: int) -> list[dict]:
    """The PR's checks (``name``, ``bucket``), [] if none yet. With none, ``gh pr checks``
    prints "no checks reported" instead of JSON (and exits 1 in some gh versions)."""
    out = _run("gh", "pr", "checks", str(number), "--repo", GH_REPO, "--json", "name,bucket",
               check=False).stdout
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return []


def _wait_for_checks(number: int, tries: int = 60) -> None:
    for _ in range(tries):   # CI takes a few seconds to register its jobs after a push
        if _checks(number):
            return
        time.sleep(5)
    sys.exit(f"no checks appeared on #{number}; not merging")


def _watch_checks(number: int, settle: int = 20) -> None:
    """Watch until every check has passed, including jobs created only when the ones they
    ``need`` finish (they did not exist when the first ``--watch`` returned)."""
    while True:
        if subprocess.run(["gh", "pr", "checks", str(number), "--repo", GH_REPO, "--watch",
                           "--fail-fast", "--interval", "30"], cwd=REPO,
                          stdout=subprocess.DEVNULL).returncode:
            sys.exit("a check failed; not merging")
        time.sleep(settle)
        checks = _checks(number)
        if any(c["bucket"] == "fail" for c in checks):
            sys.exit("a check failed; not merging")
        if not any(c["bucket"] == "pending" for c in checks):
            print("checks passed: " + ", ".join(c["name"] for c in checks), flush=True)
            return


def _merge(number: int) -> None:
    print("waiting for checks...", flush=True)
    _wait_for_checks(number)
    _watch_checks(number)
    if _run("gh", "pr", "merge", str(number), "--repo", GH_REPO, "--merge",
            check=False).returncode:
        _run("gh", "api", "-X", "PUT", f"repos/{GH_REPO}/pulls/{number}/merge",
             "-f", "merge_method=merge")
    print(f"merged #{number}", flush=True)


def _run_view(run_id: int) -> dict:
    return json.loads(_run("gh", "run", "view", str(run_id), "--repo", GH_REPO, "--json",
                           "attempt,startedAt").stdout)


def _watch(run_id: int) -> bool:
    return subprocess.run(["gh", "run", "watch", str(run_id), "--repo", GH_REPO, "--exit-status",
                           "--interval", "30"], cwd=REPO, stdout=subprocess.DEVNULL).returncode == 0


def _rerun_started(run_id: int, attempt: int, tries: int = 24) -> bool:
    """Whether ``main-health.yml`` re-ran ``run_id`` (its attempt went past ``attempt``)."""
    for _ in range(tries):
        if _run_view(run_id)["attempt"] > attempt:
            return True
        time.sleep(5)
    return False


def _watch_run(workflow: str, event: str, sha: str, failed: str, *, after: str = "",
               rerun: bool = False) -> str:
    """Watch ``workflow``'s newest run on ``sha`` started by ``event`` and created at or after
    ``after`` to the end; exit with ``failed`` if it fails. With ``rerun``, a failure re-run
    by main-health.yml is watched again. Returns when its final attempt started (ISO time):
    a Pages run created after that is the one the final attempt started."""
    for _ in range(60):   # the run can take a few seconds to appear
        runs = json.loads(_run("gh", "run", "list", "--repo", GH_REPO, "-w", workflow, "-e", event,
                               "--commit", sha, "--json", "databaseId,createdAt").stdout)
        runs = [r for r in runs if r["createdAt"] >= after]
        if runs:
            run_id = runs[0]["databaseId"]
            print(f"waiting for {workflow} on {sha[:7]}...", flush=True)
            ok = _watch(run_id)
            if not ok and rerun and _run_view(run_id)["attempt"] == 1 and _rerun_started(run_id, 1):
                print(f"{workflow} failed; waiting for its re-run...", flush=True)
                ok = _watch(run_id)
            if not ok:
                sys.exit(failed)
            return _run_view(run_id)["startedAt"]
        time.sleep(5)
    sys.exit(f"no {workflow} run appeared for {sha[:7]}")


def _wait_for_pages(sha: str) -> None:
    done = _watch_run("tests", "push", sha, f"the tests failed on main at {sha[:7]}, and on the "
                      "re-run; the site was not deployed (main-health.yml opens an issue)", rerun=True)
    # the Pages run the final attempt started, not one a failed first attempt did
    _watch_run("pages", "workflow_run", sha, "the Pages deploy failed", after=done)


def _live(path: str, sha: str) -> bytes | None:
    """The live copy of ``path``, or None if it cannot be fetched (a 404 before the deploy
    reaches the CDN, a timeout): the caller retries, and a raise would skip the clean-up."""
    url = LIVE + path.removeprefix("site/").removesuffix("index.html") + f"?v={sha[:7]}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:   # ?v= skips the CDN's cached copy
            return r.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"  could not fetch {path}: {exc}", flush=True)
        return None


def _verify(paths: list[str], sha: str) -> bool:
    ok = True
    for path in paths:
        shown = subprocess.run(["git", "show", f"{sha}:{path}"], cwd=REPO, capture_output=True)
        if shown.returncode:   # the PR deleted it
            continue
        want = shown.stdout
        for _ in range(6):   # the CDN can lag the deploy by a minute
            if _live(path, sha) == want:
                break
            time.sleep(10)
        else:
            print(f"  STALE {path}")
            ok = False
    population = _live("site/data/tax-simulator/population.json", sha)
    kernel_js = _live("site/assets/simulator/kernel.js", sha)
    if population is None or kernel_js is None:
        print("  could not fetch the simulator population or kernel.js to compare formats")
        print(f"live site does NOT match {sha[:7]}", flush=True)
        return False
    version = json.loads(population)["web_format_version"]
    kernel = re.search(rb"WEB_FORMAT_VERSION = (\d+)", kernel_js)
    if not kernel or int(kernel.group(1)) != version:
        print(f"  simulator population is format {version}, kernel.js expects "
              f"{kernel and int(kernel.group(1))}")
        ok = False
    print(f"live site {'matches' if ok else 'does NOT match'} {sha[:7]} "
          f"({len(paths)} changed site files)", flush=True)
    return ok


def _prune_worktrees():
    spec = importlib.util.spec_from_file_location("prune_worktrees",
                                                  Path(__file__).with_name("prune_worktrees.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_up(branch: str) -> None:
    # From the main checkout: run from inside the PR's worktree, `git worktree remove` of
    # that tree used to fail and leave it behind (#109's did).
    prune = _prune_worktrees()
    main_tree = prune.main_checkout(REPO)
    for tree, tree_branch in prune.worktrees(main_tree):
        if tree_branch == branch:
            if subprocess.run(["git", "worktree", "remove", str(tree)], cwd=main_tree,
                              capture_output=True).returncode:
                print(f"kept {tree}: it has uncommitted changes")
                return
            print(f"removed worktree {tree}")
    if subprocess.run(["git", "branch", "-D", branch], cwd=main_tree,
                      capture_output=True).returncode == 0:
        print(f"deleted local branch {branch}")
    try:
        here = Path.cwd()
    except FileNotFoundError:   # we stood in the PR's worktree, just removed
        here = main_tree
    prune.sweep(main_tree, go=True, here=here)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("number", type=int)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    pr = _pr(args.number)
    if pr["state"] == "OPEN" and not args.no_merge:
        _merge(args.number)
        pr = _pr(args.number)
    if pr["state"] != "MERGED":
        sys.exit(f"#{args.number} is {pr['state']}")
    sha = pr["mergeCommit"]["oid"]
    _run("git", "fetch", "-q", "origin")

    site_files = [path for path in _pr_files(args.number) if path.startswith("site/")]
    ok = True
    if site_files:
        _wait_for_pages(sha)
        ok = _verify(site_files, sha)
    else:
        print("no site/ changes, so nothing deploys")
    _clean_up(pr["headRefName"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
