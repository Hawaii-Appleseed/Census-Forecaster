"""scripts/land_pr.py: the file list it verifies the live site against."""
from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("land_pr", REPO / "scripts" / "land_pr.py")
land_pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(land_pr)


def _fake_run(stdout: str, calls: list):
    def run(*cmd, check=True):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    return run


def test_every_file_of_a_big_pr_is_listed_not_the_first_hundred(monkeypatch):
    names = [f"packages/x/f{i}.py" for i in range(250)] + ["site/act-24/index.html", "site/data/a.csv"]
    calls: list = []
    monkeypatch.setattr(land_pr, "_run", _fake_run("\n".join(names) + "\n", calls))
    files = land_pr._pr_files(59)
    assert len(files) == 252 and "site/act-24/index.html" in files
    cmd = calls[0]
    assert cmd[:3] == ("gh", "api", "--paginate") and cmd[3] == f"repos/{land_pr.GH_REPO}/pulls/59/files"


def test_a_pr_with_no_site_files_lists_none_of_them(monkeypatch):
    monkeypatch.setattr(land_pr, "_run", _fake_run("a.py\nb.py\n", []))
    assert [f for f in land_pr._pr_files(1) if f.startswith("site/")] == []


def test_the_pr_view_no_longer_asks_for_the_capped_file_list(monkeypatch):
    calls: list = []
    monkeypatch.setattr(land_pr, "_run", _fake_run('{"state": "OPEN", "headRefName": "b", "mergeCommit": null}', calls))
    land_pr._pr(5)
    assert "files" not in calls[0][-1].split(",")


def test_a_failed_live_fetch_is_retried_not_raised(monkeypatch):
    """A 404 or timeout from the CDN before the deploy reaches it used to raise out of the
    retry loop, before the clean-up ran."""
    import urllib.error

    def fail(*a, **k):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(land_pr.urllib.request, "urlopen", fail)
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    assert land_pr._live("site/index.html", "abcdef1") is None
    assert land_pr._verify([], "abcdef1") is False


def test_merge_waits_for_checks_to_be_reported(monkeypatch):
    """Right after a push gh reports no checks, and ``--watch`` exits non-zero on that; land_pr
    read it as a failed check and refused to merge (PR #134)."""
    replies = iter(["no checks reported on the 'b' branch\n", "[]", '[{"name": "smoke"}]'])
    calls: list = []

    def run(*cmd, check=True):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=next(replies), stderr="")

    monkeypatch.setattr(land_pr, "_run", run)
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    land_pr._wait_for_checks(134)
    assert len(calls) == 3 and calls[0][:3] == ("gh", "pr", "checks")


def test_no_checks_ever_stops_without_merging(monkeypatch):
    monkeypatch.setattr(land_pr, "_run", _fake_run("no checks reported\n", []))
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="no checks appeared"):
        land_pr._wait_for_checks(7, tries=3)


def test_jobs_created_after_the_first_watch_are_watched_too(monkeypatch):
    """The tests need smoke, so GitHub creates them only when it passes; a watch that returned
    on smoke alone would merge with them unrun."""
    replies = iter(['[{"name": "smoke", "bucket": "pass"}, {"name": "test (3.12)", "bucket": "pending"}]',
                    '[{"name": "smoke", "bucket": "pass"}, {"name": "test (3.12)", "bucket": "pass"}]'])
    watches: list = []
    monkeypatch.setattr(land_pr, "_run", lambda *cmd, check=True:
                        subprocess.CompletedProcess(cmd, 0, stdout=next(replies), stderr=""))
    monkeypatch.setattr(land_pr.subprocess, "run", lambda cmd, **k:
                        watches.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    land_pr._watch_checks(134)
    assert len(watches) == 2 and "--watch" in watches[0]


def test_a_failed_later_job_stops_the_merge(monkeypatch):
    monkeypatch.setattr(land_pr, "_run", _fake_run('[{"name": "smoke", "bucket": "pass"}, '
                                                   '{"name": "test (3.10)", "bucket": "fail"}]', []))
    monkeypatch.setattr(land_pr.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="a check failed"):
        land_pr._watch_checks(7)


def _fake_gh(monkeypatch, *, watch_results, attempts=(1,)):
    """``gh run list`` gives one run per workflow, ``gh run view`` the next of ``attempts`` (then
    the last again); each ``gh run watch`` returns the next of ``watch_results`` (True: passed)."""
    calls: list = []
    attempt = itertools.chain(attempts, itertools.repeat(attempts[-1]))

    def run(*cmd, check=True):
        calls.append(cmd)
        if cmd[:3] == ("gh", "run", "list"):
            workflow = cmd[cmd.index("-w") + 1]
            out = [{"databaseId": 1 if workflow == "tests" else 2, "createdAt": "2026-12-03T17:00:00Z"}]
        else:
            out = {"attempt": next(attempt), "startedAt": "2026-12-03T16:59:00Z"}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

    results = iter(watch_results)
    monkeypatch.setattr(land_pr, "_run", run)
    monkeypatch.setattr(land_pr.subprocess, "run",
                        lambda cmd, **k: subprocess.CompletedProcess(cmd, 0 if next(results) else 1))
    monkeypatch.setattr(land_pr.time, "sleep", lambda s: None)
    return calls


def _lists(calls):
    return [(c[c.index("-w") + 1], c[c.index("-e") + 1]) for c in calls if c[:3] == ("gh", "run", "list")]


def test_the_deploy_waits_for_the_tests_on_main_first(monkeypatch):
    """pages.yml runs on the tests completing, so its run appears only after them."""
    calls = _fake_gh(monkeypatch, watch_results=[True, True])
    land_pr._wait_for_pages("abcdef1234")
    assert _lists(calls) == [("tests", "push"), ("pages", "workflow_run")]


def test_a_first_failure_waits_for_main_healths_rerun(monkeypatch):
    calls = _fake_gh(monkeypatch, watch_results=[False, True, True], attempts=(1, 1, 2, 2))
    land_pr._wait_for_pages("abcdef1234")
    assert _lists(calls) == [("tests", "push"), ("pages", "workflow_run")]


def test_a_failed_rerun_means_no_deploy(monkeypatch):
    """A red run on main means no deploy; land_pr says so instead of waiting for Pages."""
    calls = _fake_gh(monkeypatch, watch_results=[False, False], attempts=(1, 1, 2, 2))
    with pytest.raises(SystemExit, match="the tests failed on main at abcdef1"):
        land_pr._wait_for_pages("abcdef1234")
    assert _lists(calls) == [("tests", "push")]


def test_the_pages_run_of_a_failed_first_attempt_is_not_the_one_watched(monkeypatch):
    """After a re-run there are two Pages runs on the commit; only one created after the final
    attempt started is the deploy."""
    calls = _fake_gh(monkeypatch, watch_results=[True])
    with pytest.raises(SystemExit, match="no pages run appeared"):
        land_pr._watch_run("pages", "workflow_run", "abcdef1234", "failed", after="2026-12-03T17:05:00Z")
    assert len(_lists(calls)) == 60
