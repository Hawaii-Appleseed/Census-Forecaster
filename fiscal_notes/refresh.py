"""``refresh``: score saved reports again on the current model, or say which ones are out of date.

The record of a report is its reading, its settings (``<name>.run.json``) and its score; the pages are
rebuilt from them. Nothing here calls a language model. A report that cannot be rebuilt keeps its old
figures and is marked so that nobody quotes it.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import functools
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fiscal_notes import ask, freshness
from fiscal_notes import report as rp
from fiscal_notes.note import signed
from fiscal_notes.score import REPO, runs_dir

SCRATCH = ".refresh-"
NO_RUN_FILE = "cannot refresh: run `confirm` again"
CURRENT, MOVED, OUT_OF_DATE = "current", "moved", "out of date"
EYEBROW = "Out of date: do not quote"
_MARK = re.compile(r"\n?<!--stale-->.*?<!--/stale-->", re.DOTALL)
_EYEBROW = re.compile(r'<div class="eyebrow">[^<]*</div>')
_PATH = re.compile(r"(?<![\w.])/(?:[^\s/,;:'\"()]+/)+(?=[^\s,;:'\"()])")
_SETTINGS = ("reading", "reading_sha256", "raise", "set", "every_year", "title", "no_pdf", "no_stress",
             "population", "date", "result")


class Unbuildable(Exception):
    """One report that cannot be rebuilt; the message is printed on it."""


@dataclass
class Row:
    name: str
    page: Path
    status: str
    title: str = ""
    before: str = ""
    after: str = ""
    why: str = ""
    figure: str = ""
    average: str = ""
    date: str = ""
    population: str = ""


# --------------------------------------------------------------------------- finding and reading


def find(roots: list[Path]) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """(run files, reports with no run file), each as (name to show, path)."""
    runs: dict[Path, str] = {}
    orphans: dict[Path, str] = {}
    for root in roots:
        if root.is_file():
            runs[root.resolve()] = root.name.removesuffix(".run.json")
            continue
        for kind, suffix in ((runs, ".run.json"), (orphans, ".report.html")):
            for path in sorted(root.rglob(f"*{suffix}")):
                relative = path.relative_to(root)
                if any(p.startswith(SCRATCH) for p in relative.parts):
                    continue
                name = str(relative).removesuffix(suffix)
                if kind is orphans and path.with_name(path.name.removesuffix(suffix) + ".run.json").exists():
                    continue
                kind.setdefault(path.resolve(), name)
    return [(n, p) for p, n in runs.items()], [(n, p) for p, n in orphans.items()]


def load_run(path: Path) -> dict:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["version"] != ask.RUN_VERSION or any(k not in run for k in _SETTINGS):
            raise ValueError("not a run file this version wrote")
        run["result"]["average"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Unbuildable(f"the saved settings cannot be read ({e}); run `confirm` again") from e
    return run


def _page(run_path: Path, suffix: str = "report.html") -> Path:
    return run_path.with_name(run_path.name.removesuffix("run.json") + suffix)


def _reading(run_path: Path, run: dict) -> Path:
    """The saved reading, as it was when the report was made."""
    path = (run_path.parent / run["reading"]).resolve()
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        raise Unbuildable(f"the saved reading {path.name} cannot be read ({e.strerror or e})") from e
    if digest != run["reading_sha256"]:
        raise Unbuildable(f"the saved reading {path.name} has changed since this report was made")
    return path


def _population(run: dict) -> Path:
    return Path(run["population"]) if run["population"] else runs_dir() / "tax_simulator"


def _plain(words: str) -> str:
    """A reason as it goes on a report: one line, without this machine's folders."""
    return _PATH.sub("", " ".join(words.split()))


def _short_figures(result: dict) -> str:
    average = signed(result["average"])
    return f"{result['setting']}, {average}" if result["setting"] else average


def _row(name: str, run_path: Path, run: dict, status: str, **kw) -> Row:
    result = run["result"]
    return Row(name, _page(run_path), status, title=result["title"], figure=result["setting"] or "none filled",
               average=signed(result["average"]), date=run["date"],
               population=freshness.short(result["population_git_sha"]), **kw)


# --------------------------------------------------------------------------- what moved


def moved(old: dict, new: dict) -> list[str]:
    """The differences that show at the precision a report prints."""
    out = []
    if old["setting"] != new["setting"]:
        out.append(f"filled figure {old['setting']} -> {new['setting']}")
    for key, words in (("average", "yearly average"), ("low", "low average"), ("high", "high average")):
        a, b = signed(old[key]), signed(new[key])
        if a != b:
            out.append(f"{words} {a} -> {b}")
    for year in sorted({*old["by_year"], *new["by_year"]}):
        a, b = signed(old["by_year"].get(year)), signed(new["by_year"].get(year))
        if a != b:
            out.append(f"{year} {a} -> {b}")
    if set(old["missed"]) != set(new["missed"]):
        out.append(f"missed years {', '.join(old['missed']) or 'none'} -> {', '.join(new['missed']) or 'none'}")
    if old["stress"] != new["stress"]:
        a, b = (f"{s[0]} of {s[1]}" if s else "not run" for s in (old["stress"], new["stress"]))
        out.append(f"stress cases that reach the goal {a} -> {b}")
    return out


# --------------------------------------------------------------------------- rebuilding one report


def rebuild_report(run_path: Path, run: dict, *, no_pdf: bool, scorer: Callable | None,
                   scorer_loader: Callable) -> tuple[dict, list[str], str | None]:
    """Score again with the saved settings, beside the old files, and swap the new ones in only when all of
    it worked. Returns (new figures, what moved, why there is no PDF)."""
    reading_path = _reading(run_path, run)
    reading = ask.load_reading(reading_path)
    home, name = run_path.parent, run_path.name.removesuffix(".run.json")
    if reading.name != name:
        raise Unbuildable(f"the saved reading is for {reading.name}, not {name}")
    if stop := ask._stop_reason(reading, run["raise"], run["set"]):
        raise Unbuildable(stop[0])
    skip_pdf = no_pdf or run["no_pdf"]
    with tempfile.TemporaryDirectory(prefix=SCRATCH, dir=home) as scratch:
        scratch = Path(scratch)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = ask.score_reading(
                reading, scratch, raise_=run["raise"], set_=run["set"], every_year=run["every_year"],
                population=run["population"], scorer=scorer, scorer_loader=scorer_loader,
                reading_path=reading_path, title=run["title"], no_pdf=skip_pdf, no_stress=run["no_stress"],
                home=home)
        lines = said.getvalue().splitlines()
        if code:
            raise Unbuildable(next((ln for ln in reversed(lines) if ln.strip()), "scoring gave no answer"))
        no_print = next((ln.removeprefix("No PDF: ") for ln in lines if ln.startswith("No PDF: ")), None)
        new = json.loads((scratch / run_path.name).read_text(encoding="utf-8"))
        changes = moved(run["result"], new["result"])
        new["no_pdf"] = run["no_pdf"]
        new["last_refresh"] = {"date": new["date"], "status": MOVED if changes else CURRENT, "moved": changes,
                               "before": run["result"], "after": new["result"]}
        for suffix in ask.OUTPUT_SUFFIXES:
            built, old = scratch / f"{name}.{suffix}", home / f"{name}.{suffix}"
            if built.exists():
                os.replace(built, old)
            else:
                old.unlink(missing_ok=True)       # an old PDF beside a new page would be stale
        _write_json(run_path, new, scratch)
    return new, changes, no_print


def _write_json(path: Path, data: dict, scratch: Path) -> None:
    part = scratch / path.name
    part.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)


def _mark_note(note: Path, reason: str) -> None:
    """The same warning under the note's heading."""
    if note.exists():
        top, _, rest = _MARK.sub("", note.read_text(encoding="utf-8")).partition("\n")
        block = (f"<!--stale-->\n**OUT OF DATE: do not quote.** It could not be rebuilt on the current model, so its "
                 f"figures are old. Reason: {_cell(reason.rstrip('.'))}.\n<!--/stale-->")
        note.write_text(f"{top}\n{block}\n{rest}", encoding="utf-8")


def mark_stale(run_path: Path, reason: str, *, print_pdf: bool) -> str | None:
    """Mark the old report and note "do not quote" and print it again, or remove its PDF. Returns a line to show when
    there is no PDF."""
    page, pdf = _page(run_path), _page(run_path, "report.pdf")
    had = pdf.exists()
    _mark_note(_page(run_path, "note.md"), reason)
    pdf.unlink(missing_ok=True)                    # first, so no clean-looking PDF can outlive a failure here
    if not page.exists():
        return "there is no report page to mark"
    block = ('<!--stale--><div class="callout" style="margin-bottom:16px"><p><strong>Do not quote this report.</strong> It could not be '
             f"rebuilt on the current model, so its figures are old. Reason: {rp.e(reason.rstrip('.'))}.</p></div><!--/stale-->")
    head = f'<div class="eyebrow">{EYEBROW}</div>\n{block}'
    text = _MARK.sub("", page.read_text(encoding="utf-8"))
    text, found = _EYEBROW.subn(lambda _: head, text, count=1)
    if not found:
        text, found = re.subn(r"<main[^>]*>|<body[^>]*>", lambda m: f"{m[0]}\n{head}", text, count=1)
    page.write_text(text if found else f"{head}\n{text}", encoding="utf-8")
    if not print_pdf:
        return "the old PDF was removed" if had else None
    failed = rp.write_pdf(page, pdf)
    if failed:
        pdf.unlink(missing_ok=True)
        return f"No PDF: {failed}"
    return None


def refresh_one(name: str, run_path: Path, *, no_pdf: bool, scorer: Callable | None,
                scorer_loader: Callable) -> Row:
    run = None
    try:
        run = load_run(run_path)
        new, changes, no_print = rebuild_report(run_path, run, no_pdf=no_pdf, scorer=scorer,
                                                scorer_loader=scorer_loader)
    except Exception as e:      # whatever stops one report, the others are still rebuilt
        known = isinstance(e, (Unbuildable, ask.AskError, ask.ScoreError))
        reason = _plain(str(e) if known else f"scoring stopped with an error ({type(e).__name__}: {e})")
    else:
        return _row(name, run_path, new, new["last_refresh"]["status"], before=_short_figures(run["result"]),
                    after=_short_figures(new["result"]),
                    why="; ".join(changes) or "nothing" + (f" (no PDF: {no_print})" if no_print else ""))
    try:
        note = mark_stale(run_path, reason,
                          print_pdf=not no_pdf and (run is None or not run["no_pdf"]
                                                    or _page(run_path, "report.pdf").exists()))
        if run is not None:
            run["last_refresh"] = {"date": dt.date.today().isoformat(), "status": OUT_OF_DATE, "reason": reason,
                                   "before": run["result"], "after": None}
            with tempfile.TemporaryDirectory(prefix=SCRATCH, dir=run_path.parent) as scratch:
                _write_json(run_path, run, Path(scratch))
    except OSError as e:
        note = f"could not mark the report ({e.strerror or e}); do not use its files"
    why = f"{reason} ({note})" if note else reason
    if run is None:
        return Row(name, _page(run_path), OUT_OF_DATE, title=name, after=OUT_OF_DATE, why=why)
    return _row(name, run_path, run, OUT_OF_DATE, before=_short_figures(run["result"]), after=OUT_OF_DATE, why=why)


# --------------------------------------------------------------------------- --check


def reasons(run_path: Path, run: dict, state: dict) -> list[str]:
    """Why this report is out of date; empty when it is current. Reads only."""
    out = []
    last = run.get("last_refresh") or {}
    if last.get("status") == OUT_OF_DATE:
        out.append(f"the last refresh could not rebuild it: {last['reason']}")
    try:
        _reading(run_path, run)
    except Unbuildable as e:
        out.append(_plain(str(e)))
    if not _page(run_path).exists():
        out.append("there is no report page")
    result = run["result"]
    if stale := freshness.sentence(state):
        out.append(stale)
    built = state.get("built") or {}
    then = result["population_git_sha"], result["population_created_at"]
    if then != (built.get("git_sha"), built.get("created_at")):
        def stamp(sha, when):
            return f"{freshness.short(sha)} built {when or 'at an unknown time'}"

        out.append(f"scored on population {stamp(*then)}; the current one is "
                   f"{stamp(built.get('git_sha'), built.get('created_at'))}")
    sha = result["model_git_sha"]
    changed = freshness.report_changed_since(sha) if sha else None
    if changed is None:
        out.append("cannot tell what changed since its model commit")
    elif changed:
        out.append(f"code changed since model commit {freshness.short(sha)}: {freshness.named(changed)}")
    if result["code_dirty"] is not False:
        out.append("it was scored with uncommitted code, or that could not be told")
    return out


def check(runs: list, orphans: list, states: Callable) -> int:
    stale = len(orphans)
    for name, path in runs:
        try:
            run = load_run(path)
            why = reasons(path, run, states(_population(run)))
        except Unbuildable as e:
            why = [_plain(str(e))]
        stale += bool(why)
        print(f"{name}: {OUT_OF_DATE if why else CURRENT}")
        for line in why:
            print(f"  - {line}")
    for name, _ in orphans:
        print(f"{name}: {NO_RUN_FILE}")
    print(f"{len(runs) + len(orphans) - stale} current, {stale} out of date. Nothing was written.")
    return 1 if stale else 0


# --------------------------------------------------------------------------- output


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("&", "&amp;").replace("<", "&lt;").replace("|", "\\|")


def write_index(root: Path, rows: list[Row]) -> Path:
    out = ["# Fiscal note reports", "", "Drafts, not reviewed. Dollar figures are $ millions a year on average.", "",
           "| Report | Title | Main figure | Yearly average | Date | Population commit | Status |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        link = os.path.relpath(r.page, root.resolve()).replace(" ", "%20")
        cells = [f"[{_cell(r.name)}]({link})",
                 *map(_cell, (r.title, r.figure, r.average, r.date, r.population, r.status))]
        out.append(f"| {' | '.join(cells)} |")
    path = root / "index.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def summary(rows: list[Row]) -> str:
    table = [["Report", "Before", "After", "What moved"],
             *([r.name, r.before or "-", r.after or "-", r.why] for r in rows)]
    widths = [max(len(line[i]) for line in table) for i in range(3)]
    out = ["Figures are the filled figure (if any) and the yearly average, $ millions."]
    out += ["  ".join([*(c.ljust(w) for c, w in zip(line, widths, strict=False)), line[3]]) for line in table]
    return "\n".join(out)


# --------------------------------------------------------------------------- the command


def rebuild_model() -> int:
    return subprocess.run([sys.executable, str(REPO / "scripts" / "rerun_models.py")], cwd=REPO).returncode


def _stale_populations(runs: list, states: Callable) -> list[str]:
    """One line for each population in use that is behind, or cannot be told."""
    dirs = set()
    for _, path in runs:
        with contextlib.suppress(Unbuildable):
            dirs.add(_population(load_run(path)))
    out = []
    for d in sorted(dirs):
        state = states(d)
        if words := freshness.sentence(state):
            out.append(f"{d}: {words}")
            out += [f"  {f}" for f in state["behind"]]
    return out


def cmd_refresh(args, scorer: Callable | None = None, *, scorer_loader: Callable | None = None,
                states: Callable | None = None, rebuild: Callable[[], int] = rebuild_model) -> int:
    states = functools.cache(states or freshness.population_state)
    if args.check and args.rebuild_model:
        print("ERROR: --check writes nothing, so it cannot go with --rebuild-model", file=sys.stderr)
        return ask.EXIT_USAGE
    default = runs_dir() / "fiscal_notes" / "ask"
    roots = [Path(p) for p in args.paths] or [default]
    for root in roots:
        if args.paths and not (root.is_dir() or (root.is_file() and root.name.endswith(".run.json"))):
            print(f"ERROR: {root} is not a directory or a .run.json file", file=sys.stderr)
            return ask.EXIT_USAGE
    if args.rebuild_model:
        if runs_dir().resolve() != (REPO / "runs").resolve():
            print(f"ERROR: --rebuild-model builds {REPO / 'runs'}, but the runs directory is {runs_dir()}; "
                  "run it from that checkout", file=sys.stderr)
            return ask.EXIT_USAGE
        if code := rebuild():
            print(f"ERROR: rebuilding the model failed (exit {code}); no report was touched", file=sys.stderr)
            return 1
    runs, orphans = find(roots)
    if not runs and not orphans:
        print(f"No reports under {', '.join(map(str, roots))}.")
        return 0
    if args.check:
        return check(runs, orphans, states)
    if stale := _stale_populations(runs, states):
        print("Nothing was refreshed or written: the simulator population cannot be relied on.", file=sys.stderr)
        print("\n".join(stale), file=sys.stderr)
        print(f"Rebuild it with `{freshness.REBUILD}` (or refresh --rebuild-model).", file=sys.stderr)
        return 1
    loader = functools.cache(scorer_loader or ask.load_scorer)     # one population load for all reports
    rows = []
    for name, path in runs:
        print(f"Refreshing {name}", flush=True)
        rows.append(refresh_one(name, path, no_pdf=args.no_pdf, scorer=scorer, scorer_loader=loader))
    rows += [Row(name, page, NO_RUN_FILE, title=name, why=NO_RUN_FILE) for name, page in orphans]
    rows.sort(key=lambda r: r.name)
    print()
    print(summary(rows))
    if len(roots) == 1 and roots[0].is_dir():
        print(f"wrote {write_index(roots[0], rows)}")
    if any(r.status == MOVED for r in rows):
        command = shlex.join(["python", "-m", "fiscal_notes", "publish", *args.paths])
        print(f"Figures moved. The staff hub has the new ones only after `{command}`.")
    return 1 if any(r.status in (OUT_OF_DATE, NO_RUN_FILE) for r in rows) else 0
