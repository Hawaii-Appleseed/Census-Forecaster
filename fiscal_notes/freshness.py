"""Is the simulator population behind the code that would score with it?

A report is a saved reading plus the model. The population in ``runs/tax_simulator`` is built once and then
scored by whatever code is checked out, so the two can drift apart with nothing to show it.
:func:`population_state` compares the commits the population records with the working tree.

Two limits, both accepted. It over-flags: any change to a source file on the listed paths counts, a comment
included. And it does not see untracked files, so a new input that was never committed goes unnoticed.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
REBUILD = "python scripts/rerun_models.py"
DIRTY = "-dirty"
BASE_RUN = "sb3125_cd2_enhanced"      # beside the population: the run of the step that makes the calibrated base

#: Beyond the builder's ``CODE_PATHS``: the chain steps that make the calibrated base and the credits run, the
#: packages and data they read, and the two Rust crates.
EXTRA_PATHS = (
    "packages/common/src", "packages/census_forecaster/src", "packages/pums_estimator/src",
    "packages/units_rs", "packages/taxcalc_wasm", "packages/data", "packages/tax_modeler/config", "data",
    "chain/forecast_sb3125_enhanced.py", "chain/forecast_working_family_credits.py",
    "scripts/poverty_impact_report.py",
)
#: What turns a saved reading into a report, beside the above.
REPORT_PATHS = ("fiscal_notes", "tax_law")
#: In those two, what no report passes through (a test checks that ``ask`` imports none of it).
NOT_IN_A_REPORT = (
    *(f"fiscal_notes/{n}" for n in (
        "__main__.py", "_lrt_fetch.py", "ask_eval.py", "cli.py", "diff.py", "examples", "expectations.py", "hub.py",
        "public.py",
        "publish.py",
        "refresh.py", "state_expectations.py", "state_taxes.py")),
    *(f"tax_law/{n}" for n in ("__main__.py", "cli.py", "export.py", "model_check.py")),
)
SOURCE_SUFFIXES = frozenset({
    ".py", ".rs", ".toml", ".lock", ".js", ".wasm",                                 # code
    ".json", ".csv", ".tsv", ".yaml", ".yml", ".txt", ".parquet", ".xlsx", ".xls",  # data and parameters
    ".pkl", ".npz", ".gz"})
_STAMPS = (("built", "the population"), ("calibrated_base", "its calibrated base"), ("credits", "the credits run"))


def number_paths() -> tuple[str, ...]:
    """The code that makes the numbers, relative to the repository root."""
    from tax_modeler.simulator.web import CODE_PATHS

    return (*CODE_PATHS, *EXTRA_PATHS)


def report_changed_since(sha: str, repo: Path = REPO) -> list[str] | None:
    """As :func:`changed_since`, for all that turns a saved reading into a report."""
    changed = changed_since(sha, (*number_paths(), *REPORT_PATHS), repo)
    if changed is None:
        return None
    return [f for f in changed if not any(f == x or f.startswith(f"{x}/") for x in NOT_IN_A_REPORT)]


def is_source(path: str) -> bool:
    p = PurePosixPath(path)
    test = "tests" in p.parts or p.name.startswith("test_") or p.name.endswith(".test.js")
    return not test and p.suffix in SOURCE_SUFFIXES


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def changed_since(sha: str, paths: tuple[str, ...], repo: Path = REPO) -> list[str] | None:
    """Tracked source files under ``paths`` that differ between commit ``sha`` and the working tree; None when
    that cannot be told (no git, or a commit this clone does not have)."""
    if _git(repo, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}") is None:
        return None
    out = _git(repo, "diff", "--name-only", "--no-renames", "-z", sha, "--", *(f":(top){p}" for p in paths))
    return None if out is None else sorted(f for f in out.split("\0") if f and is_source(f))


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _confirmed_base(base: dict | None, built: dict | None, manifest: dict) -> dict | None:
    """The base's stamp, or that of the later run that made the same base again.

    ``save_calibrated_base`` leaves an identical file as it is, old commit included, so after a rebuild that
    changed nothing the base's own commit is older than the code it was last made with. The manifest of the step
    that makes it says when that step last ran. It counts only if it ran after this base was written and before
    the population was built, since the population then read what that run left.
    """
    if not (base and built and manifest.get("git_sha")):
        return base
    try:
        wrote, ran, used = (dt.datetime.fromisoformat(d["created_at"]) for d in (base, manifest, built))
        return manifest if wrote <= ran <= used else base
    except (KeyError, TypeError, ValueError):
        return base


def population_state(pop_dir: str | Path, repo: Path = REPO) -> dict:
    """The commits of the population in ``pop_dir`` and what changed since them.

    ``built``, ``calibrated_base`` and ``credits`` (``git_sha``, ``created_at``; None when there is no
    credits table), ``behind`` (files), ``dirty`` (which parts were built from uncommitted code), ``unknown``
    (why it cannot be told, or None) and ``current``. A file is behind when it differs from what any of the
    commits held, which takes in everything changed since the oldest of them.
    """
    pop_dir = Path(pop_dir)
    meta = _read(pop_dir / "population.json")
    base = _confirmed_base(meta.get("calibrated_base"), meta.get("built"), _read(pop_dir.parent / BASE_RUN / "manifest.json"))
    found = {"built": meta.get("built"), "calibrated_base": base,
             "credits": _read(pop_dir / "credits.json").get("source") if (pop_dir / "credits.json").exists() else None}
    state: dict = {"behind": [], "dirty": [], "unknown": None}
    behind: set[str] = set()
    for key, words in _STAMPS:
        stamp = found[key]
        state[key] = None if stamp is None else {k: stamp.get(k) for k in ("git_sha", "created_at")}
        if stamp is None and key == "credits" and not (pop_dir / "credits.json").exists():
            continue
        sha = str((stamp or {}).get("git_sha") or "")
        if sha.endswith(DIRTY):
            state["dirty"].append(words)
            sha = sha.removesuffix(DIRTY)
        if not sha or sha == "unknown":
            state["unknown"] = state["unknown"] or f"no commit is recorded for {words}"
            continue
        changed = changed_since(sha, number_paths(), repo)
        if changed is None:
            state["unknown"] = state["unknown"] or f"git here cannot compare with commit {sha}, that of {words}"
        else:
            behind.update(changed)
    state["behind"] = sorted(behind)
    state["current"] = not (state["behind"] or state["dirty"] or state["unknown"])
    return state


def named(files: list[str]) -> str:
    """Up to three file names, and how many more."""
    more = len(files) - 3
    return ", ".join(files[:3]) + (f" and {more} more" if more > 0 else "")


def sentence(state: dict | None) -> str | None:
    """Why the population may not match the code; None when it does (or nothing was checked)."""
    if not state or state["current"]:
        return None
    out = []
    if n := len(state["behind"]):
        out.append(f"{n} {'file' if n == 1 else 'files'} behind the figures changed after the simulator "
                   f"population was built ({named(state['behind'])}).")
    if state["dirty"]:
        out.append(f"Built from uncommitted code: {', '.join(state['dirty'])}.")
    if state["unknown"]:
        out.append(f"Cannot tell whether the simulator population matches the code: {state['unknown']}.")
    return " ".join(out)


def short(sha: str | None) -> str:
    """A commit for print: seven characters, and whether the code was uncommitted."""
    if not sha:
        return "unknown"
    return sha.removesuffix(DIRTY)[:7] + (" with local changes" if sha.endswith(DIRTY) else "")
