"""``ask`` and ``confirm``: bill language to a reading a person checks, then a scored plan.

Read twice, compare, show the reading, save it, and score only on a person's yes. Which path reads the
text is chosen here, not by the model: see :func:`read_text`.
"""
from __future__ import annotations

import base64
import datetime as dt
import functools
import hashlib
import json
import os
import re
import shlex
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from tax_modeler.errors import ConfigError
from tax_modeler.reform.income_tax_spec import FIRST_YEAR_RANGE, IncomeTaxSpec
from tax_modeler.solve import search

from fiscal_notes import edits as ed
from fiscal_notes import figures as fg
from fiscal_notes import freshness, law
from fiscal_notes import goal as gl
from fiscal_notes import report as rp
from fiscal_notes import report_parts as parts
from fiscal_notes import translator as tr
from fiscal_notes.note import millions, render_note, signed
from fiscal_notes.routing import mentions_state_taxes
from fiscal_notes.score import ScoreError, dumps, runs_dir, score_spec_file

SIMULATOR = "https://hawaii-appleseed.github.io/Census-Forecaster/tax-simulator/"
READING_VERSION = 1
RUN_VERSION = 1
OUTPUT_SUFFIXES = ("spec.yaml", "note.md", "score.json", "parts.json", "report.html", "report.pdf")
EDITS_PATH, TABLES_PATH = "edits", "tables"
PATH_WORDS = {
    EDITS_PATH: "edits to current law",
    TABLES_PATH: "the translator for whole bills",
}
EXIT_INVALID, EXIT_USAGE, EXIT_DISAGREE = 1, 2, 3
_TABLES = re.compile(r"of\s+(?:the\s+)?excess\s+over|plus\s+\d+(?:\.\d+)?%\s+of", re.IGNORECASE)
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SPEC_COMMENT = ("# Written by `python -m fiscal_notes ask` from bill language read by a language model.\n"
                 "# A person confirmed the reading; check it against the text before citing it.\n")


class AskError(Exception):
    """A request that cannot be carried out; the message says why."""

    def __init__(self, message: str, code: int = EXIT_USAGE):
        super().__init__(message)
        self.code = code


def which_path(text: str) -> str:
    """The path the wording calls for; :func:`read_text` also sends whole bills to the translator."""
    return TABLES_PATH if _TABLES.search(fg.mask_repealed(fg.collapse(text))) else EDITS_PATH


# --------------------------------------------------------------------------- a reading


@dataclass
class Reading:
    path: str
    name: str
    label: str
    text: str
    model: str
    response: str
    verdict: str                                   # full, partial, out_of_scope, invalid
    attempts: int = 1
    spec: dict | None = None                       # blanks left out
    first_year: int = FIRST_YEAR_RANGE[0]
    first_year_override: int | None = None
    edits: list[dict] = field(default_factory=list)
    provisions: list[dict] = field(default_factory=list)      # tables path
    blanks: list[str] = field(default_factory=list)           # what each blank is for
    assumed: list[str] = field(default_factory=list)
    not_modeled: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    end_words: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def modeled(self) -> bool:
        if self.path == EDITS_PATH:
            return bool(self.edits) and self.verdict != "invalid"
        return self.verdict in ("full", "partial")


def make_reading(path: str, response: str, text: str, name: str, label: str, model: str,
                 first_year_override: int | None = None, attempts: int = 1) -> Reading:
    """The reading one model answer gives. Deterministic: ``confirm`` calls it again on the saved answer."""
    r = Reading(path, name, label, text, model, response, "invalid", attempts=attempts,
                first_year_override=first_year_override)
    try:
        if path == EDITS_PATH:
            c = ed.check(ed.parse_edits(response), text, name, first_year_override)
            r.verdict, r.spec, r.first_year, r.problems = c.verdict, c.spec, c.first_year, c.problems
            r.assumed, r.warnings, r.end_words = c.assumed, c.warnings, c.end_words
            r.edits = c.data.get("edits", [])
            r.not_modeled = c.data.get("not_modeled", [])
            r.questions = c.data.get("questions", [])
            if r.verdict != "invalid":
                r.blanks = [ed.blank_name(r.edits[i]) for i in ed.blank_indexes(r.edits)]
        else:
            c = tr.check(tr.parse_response(response), text, name)
            r.verdict, r.problems, r.provisions, r.notes = c.verdict, c.problems, c.provisions, c.notes
            r.not_modeled = [p for p in c.provisions if not p["modeled"]]
            r.blanks = [f"section {p['section']}: {p['summary']}"
                        for p in c.provisions if p["blank"] and p["modeled"]]
            if c.spec is not None and c.verdict != "invalid":
                r.spec = IncomeTaxSpec.from_dict({"name": name, **c.spec}).to_dict()
                r.first_year = r.spec["first_year"]
    except tr.TranslationError as e:
        r.problems = [f"response could not be parsed: {e}"]
    return r


def read_once(path: str, text: str, name: str, label: str, model: str, runner: Callable[[str], str],
              first_year: int | None = None) -> Reading:
    if path == EDITS_PATH:
        t = ed.translate_edits(text, name, runner, first_year)
    else:
        t = tr.translate_bill(text, name, runner)
    return make_reading(path, t.responses[-1], text, name, label, model, first_year, t.attempts)


def read_twice(path: str, text: str, name: str, label: str, model: str, runner: Callable[[str], str],
               first_year: int | None = None) -> list[Reading]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(lambda _: read_once(path, text, name, label, model, runner, first_year), range(2)))


def canonical(spec: dict | None) -> dict | None:
    if spec is None:
        return None
    d = IncomeTaxSpec.from_dict(spec).to_dict()
    for k in ("name", "label", "metadata"):
        d.pop(k, None)
    return d


def _blank_signature(r: Reading) -> list:
    """What each blank is for, and the plan it makes when filled with a stand-in figure."""
    if r.path == TABLES_PATH:
        return sorted(p["section"] for p in r.provisions if p["blank"] and p["modeled"])
    idx = ed.blank_indexes(r.edits)
    if not idx:
        return []
    probe = ed.probe_values(r.edits)
    out = []
    for i in idx:
        e = r.edits[i]
        floors, up_to, _ = ed._thresholds(e)
        out.append([e["op"], e.get("to"), e.get("n") if e.get("to") == "top_n" else None, floors, up_to])
    filled = canonical(ed.build(r.edits, r.first_year, r.name, probe))
    return [sorted(out, key=json.dumps), filled]


def differences(a: Reading, b: Reading) -> list[str]:
    """What differs between two valid readings' plans, in words; empty when they agree."""
    x, z = canonical(a.spec), canonical(b.spec)
    bx, bz = _blank_signature(a), _blank_signature(b)
    if x == z and bx == bz:
        return []
    out = []
    if x is None or z is None:
        out.append(f"reading {'2' if x is None else '1'} models a change, the other models nothing")
    elif x != z:
        first = min(a.first_year, b.first_year)
        out += search.text_changes(IncomeTaxSpec.from_dict(a.spec), IncomeTaxSpec.from_dict(b.spec),
                                   range(first, FIRST_YEAR_RANGE[1] + 1))
        out = out or ["the two plans differ"]
    if bx != bz:
        out.append(f"blanks: reading 1 has {'; '.join(a.blanks) or 'none'}; reading 2 has "
                   f"{'; '.join(b.blanks) or 'none'}")
    return out


def merge(a: Reading, b: Reading) -> tuple[Reading, list[str]]:
    """Two agreeing readings: the one that lists more as not modeled, with the longer list of
    questions (the two lists mostly repeat each other in other words)."""
    chosen, other = (b, a) if len(b.not_modeled) > len(a.not_modeled) else (a, b)
    notes = []
    if len(chosen.not_modeled) != len(other.not_modeled):
        notes.append(f"The two readings listed different numbers of things not modeled "
                     f"({len(chosen.not_modeled)} and {len(other.not_modeled)}); the longer list is shown.")
    chosen.questions = max(chosen.questions, other.questions, key=len)
    return chosen, notes


# --------------------------------------------------------------------------- showing


def _law_spec(first_year: int) -> IncomeTaxSpec:
    return IncomeTaxSpec.from_dict({"name": "current_law", "first_year": first_year})


def _versus_law(spec: dict, first_year: int) -> list[str]:
    """``text_changes`` against current law, one line per change when both schedules change alike."""
    years = range(first_year, FIRST_YEAR_RANGE[1] + 1)
    lines = search.text_changes(_law_spec(first_year), IncomeTaxSpec.from_dict(spec), years)
    by_year: dict[str, list[str]] = {}
    for line in lines:
        m = re.match(r"(TY\d{4}): (.*)", line)
        by_year.setdefault(m[1] if m else "", []).append(m[2] if m else line)
    groups = list(by_year.values())
    if len(groups) > 1 and all(g == groups[0] for g in groups):
        return groups[0]
    return lines or ["no change to what is in force"]


def _current_law(e: dict) -> str:
    op = e["op"]
    brackets = ed.current_law()
    if op == "set_top_rate" or (op == "add_points" and e["to"] == "top"):
        top = {fs: rows[-1] for fs, rows in brackets[0]["brackets"].items()}
        return f"the top rate is {top[ed.JOINT][1]:g}% (over {ed.by_status({fs: f for fs, (f, _) in top.items()})})"
    if op == "add_points" and e["to"] in ("top_n", "all"):
        rows = brackets[0]["brackets"][ed.JOINT]
        picked = rows[-e["n"]:] if e["to"] == "top_n" else rows
        return "joint rates " + ", ".join(f"{r:g}% from ${f:,.0f}" for f, r in picked) + " (TY2027)"
    if op in ("add_points", "income_over"):
        floors, up_to, _ = ed._thresholds(e)
        parts = []
        for fs in ed.STATUSES:
            rates = [r for v in brackets for r in ed.rates_between(v["brackets"][fs], floors[fs],
                                                              up_to[fs] if up_to else None)]
            lo, hi = min(rates), max(rates)
            span = f"{lo:g}%" if lo == hi else f"{lo:g}% to {hi:g}%"
            parts.append(f"{span} above ${floors[fs]:,.0f} ({ed.STATUS_WORDS[fs]})")
        return "; ".join(parts)
    if op == "capital_gains_rate":
        return f"gains are taxed at no more than {law.values(law.GAINS)[0]:g}% ({law.cite(law.GAINS)})"
    if op in ("eitc_percent", "extend_act163", "food_excise"):
        last, (now, after) = law.act163_last_year(), law.values(law.EITC)
        eitc = f"EITC {now:g}% of federal through TY{last}, {after:g}% after ({law.cite(law.EITC)})"
        food = f"Act 163's food/excise table through TY{last}, the earlier one after ({law.cite(law.FOOD)})"
        if op == "eitc_percent":
            return eitc
        if op == "food_excise":
            return food
        return "; ".join(w for c, w in (("eitc", eitc), ("food_excise", food)) if c in e["credits"])
    return "; ".join(law.standing([law.DEDUCTION if op == "standard_deduction" else law.EXEMPTION]))


def _quote(q: str) -> str:
    q = fg.collapse(q)
    return q if len(q) <= 1500 else q[:1497] + "..."


def _laid(r: Reading) -> list[str]:
    """The plan over current law, provision by provision."""
    laid = law.changes(r.spec, r.provisions) if r.spec is not None else []
    blank = " (blanks left out)" if r.blanks else ""
    if not laid:
        return [] if r.blanks else ["", "The whole plan against current law:", "  no change to what is in force"]
    out = ["", f"The whole plan against current law{blank}:"]
    for title, lines in laid:
        out += [f"  {title}", *(f"    {ln}" for ln in lines)]
    return out


def _unscored(r: Reading) -> list[str]:
    left_out = r.provisions if r.path == TABLES_PATH else r.not_modeled
    return law.unscored(left_out, r.text, r.spec)


def render_reading(r: Reading, extra: list[str] | None = None) -> str:
    out = [f"{r.label}: the reading", f"Path: {PATH_WORDS[r.path]}."]
    if r.verdict == "invalid":
        out.append("This reading is INVALID:")
        out += [f"  - {p}" for p in r.problems]
        return "\n".join(out)
    if not r.modeled:
        out.append("\nNothing in this text can be modeled.")
    else:
        out.append(f"First tax year modeled: {r.first_year}.")
    n = 0
    if r.path == EDITS_PATH:
        for e in r.edits:
            n += 1
            out += ["", f"Change {n}", f"  Text:        \"{_quote(e['quote'])}\"",
                    f"  Model will:  {ed.describe(e)}", f"  Current law: {_current_law(e)}"]
            key = ed.FIGURE_KEY.get(e["op"])
            if e["op"] in ed.BRACKET_OPS and e[key] != ed.BLANK:
                try:
                    alone = ed.build([e], r.first_year, r.name)
                except (ed.EditError, ConfigError):          # it only applies after the other changes
                    continue
                out += [f"  Difference:  {line}" for line in _versus_law(alone, r.first_year)]
    else:
        for p in r.provisions:
            if p["modeled"]:
                n += 1
                blank = " (amount left blank in the text)" if p["blank"] else ""
                out += ["", f"Change {n} (section {p['section']})", f"  Text:        \"{_quote(p['quote'])}\"",
                        f"  Model will:  {fg.collapse(p['summary'])}{blank}"]
                if p.get("approximate"):
                    out.append(f"  Approximate: {fg.collapse(p['approximation'])}")
    if r.modeled:
        out += _laid(r)
    if r.assumed:
        out += ["", "Assumed", *(f"  - {a}" for a in r.assumed)]
    if r.not_modeled:
        out += ["", "Not modeled"]
        out += [f"  - {fg.collapse(x['summary'])}: \"{_quote(x['quote'])}\"" for x in r.not_modeled]
    if standing := law.standing(_unscored(r)):
        out += ["", "Current law in the sections the plan leaves out", *(f"  - {ln}" for ln in standing)]
    if r.questions:
        out += ["", "Open questions", *(f"  - {q}" for q in r.questions)]
    if r.notes:
        out += ["", "Reader's notes", f"  {fg.collapse(r.notes)}"]
    if r.warnings:
        out += ["", "Figures in the text that no change uses", f"  {', '.join(r.warnings)}"]
    if r.end_words:
        out += ["", "Check whether the change ends", "  The plan has no end date, but the text says: "
                + "; ".join(f'"{w}"' for w in r.end_words) + "."]
    out += [*[""] * bool(extra), *(extra or [])]
    if not r.modeled and mentions_state_taxes(r.text):
        out += ["", "This text amends a tax that `python -m fiscal_notes state-run` models."]
    return "\n".join(out)


# --------------------------------------------------------------------------- files and link


def reading_file(out: Path, name: str) -> Path:
    return out / f"{name}.reading.json"


def save_reading(r: Reading, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = reading_file(out, r.name)
    path.write_text(json.dumps({
        "version": READING_VERSION, "path": r.path, "name": r.name, "label": r.label, "model": r.model,
        "text": r.text, "text_sha256": _sha256(r.text), "first_year_override": r.first_year_override,
        "attempts": r.attempts, "questions": r.questions, "response": r.response, "spec": canonical(r.spec),
    }, indent=2, ensure_ascii=False) + "\n")
    return path


def load_reading(path: Path) -> Reading:
    try:
        d = json.loads(path.read_text())
        if d["version"] != READING_VERSION or d["path"] not in PATH_WORDS or not _NAME.fullmatch(d["name"]):
            raise ValueError("not a reading this version wrote")
        r = make_reading(d["path"], d["response"], d["text"], d["name"], d["label"], d["model"],
                         d["first_year_override"], d["attempts"])
        same = _sha256(d["text"]) == d["text_sha256"] and canonical(r.spec) == d["spec"]
        r.questions = d["questions"]
    except (OSError, ValueError, KeyError, TypeError, ConfigError) as e:
        raise AskError(f"cannot read {path}: {e}") from e
    if r.verdict == "invalid" or not same:
        raise AskError(f"{path} no longer passes the checks (was it edited?); run `ask` again", EXIT_INVALID)
    return r


def discard_outputs(out: Path, name: str) -> None:
    """Remove what an earlier ``ask`` of the same name wrote here, so nothing stale can be confirmed."""
    if reading_file(out, name).exists():
        for suffix in ("reading.json", "run.json", *OUTPUT_SUFFIXES):
            (out / f"{name}.{suffix}").unlink(missing_ok=True)


def run_file(out: Path, name: str) -> Path:
    """The settings and figures of a scored report, which ``refresh`` scores again from."""
    return out / f"{name}.run.json"


def _result(r: Reading, score: dict, goal: dict, stress: list[dict] | None, title: str | None,
            index: int | None, value: float | None) -> dict:
    """The figures ``refresh`` compares, and what they were scored with."""
    numbers = rp._numbers(score)
    prov = score.get("provenance", {})
    averages = {k: sum(v) / len(v) for k, v in numbers["scen"].items()}
    changed = freshness.report_changed_since("HEAD")
    return {
        "title": rp.heading(title, r.label),
        "setting": None if index is None else _figure_text(r.edits[index], value),
        "average": numbers["average"], "low": averages.get("low"), "high": averages.get("high"),
        "by_year": dict(zip(numbers["years"], numbers["scen"]["mid"], strict=True)),
        "missed": [y for y, _ in goal["missed"]],
        "stress": [sum(x["raises_$M"] >= goal["amount"] for x in stress), len(stress)] if stress else None,
        "model_git_sha": prov.get("model_git_sha"),
        "population_git_sha": prov.get("population_git_sha"),
        "population_created_at": prov.get("population_created_at"),
        "code_dirty": None if changed is None else bool(changed),
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def plain_spec(spec: dict) -> dict:
    """The spec without the settings that keep current law."""
    d = IncomeTaxSpec.from_dict(spec).to_dict()
    out = {"name": d["name"], "label": d["label"], "first_year": d["first_year"],
           "income_tax": {k: v for k, v in d["income_tax"].items() if v != "current_law"}}
    credits = {k: v for k, v in d.get("credits", {}).items() if v != "current_law"}
    if credits:
        out["credits"] = credits
    return out


def _js_numbers(v):
    """Numbers as ``JSON.stringify`` writes them: 14.0 is 14."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _js_numbers(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_js_numbers(x) for x in v]
    return v


def simulator_link(spec: dict) -> str:
    """``encodeSpec`` of ``site/assets/simulator/plan.js``; metadata is left out."""
    body = {k: v for k, v in spec.items() if k != "metadata"}
    raw = json.dumps(_js_numbers(body), separators=(",", ":"), ensure_ascii=False).encode()
    return f"{SIMULATOR}#plan={base64.urlsafe_b64encode(raw).decode().rstrip('=')}"


# --------------------------------------------------------------------------- the blank


def load_scorer(population: str | None):
    """(a solver ``Scorer`` on the population, its tax years)."""
    from tax_modeler.simulator.credits import load_credit_table
    from tax_modeler.simulator.population import Population
    from tax_modeler.solve.scorer import Scorer

    pop_dir = Path(population) if population else runs_dir() / "tax_simulator"
    if not (pop_dir / "population.npz").exists():
        raise ScoreError(f"no simulator population in {pop_dir} (population.npz is missing); "
                         "build it with scripts/build_simulator_population.py")
    pop = Population.load(pop_dir)
    credits_json = pop_dir / "credits.json"
    wfc = runs_dir() / "working_family_credits"
    table = None
    if credits_json.exists():
        table = json.loads(credits_json.read_text())
    elif (wfc / "revenue_by_year.csv").exists():
        table = load_credit_table(wfc, tuple(int(y) for y in pop.years))
    return Scorer(pop, table), tuple(int(y) for y in pop.years)


def _figure_text(e: dict, v: float) -> str:
    if e["op"] == "add_points":
        return f"{v:+g} points"
    return f"{v:g}%"


def set_value(r: Reading, index: int, value: float) -> dict:
    e = r.edits[index]
    lo, hi = {"add_points": (-20.0, 20.0), "eitc_percent": (0.0, 100.0)}.get(e["op"], (0.0, 99.999))
    if not lo <= value <= hi:
        raise AskError(f"--set {value:g}: {ed.blank_name(e)} takes a figure from {lo:g} to {hi:g}")
    try:
        return ed.build(r.edits, r.first_year, r.name, {index: value})
    except (ed.EditError, ConfigError) as err:
        raise AskError(f"--set {value:g} cannot be used: {err}", EXIT_INVALID) from err


@dataclass
class Solved:
    """A blank filled to reach a goal, and what is needed to look at the answer again."""

    setting: float
    spec: dict
    by_year: dict
    goal: search.Goal
    lever: object
    base: dict
    scorer: object
    affording: bool

    def again(self, goal: search.Goal) -> search.Solution:
        return (search.afford if self.affording else search.solve)(self.scorer, self.base, self.lever, goal)


def solve_value(r: Reading, index: int, raise_: float, every_year: bool, population: str | None,
                scorer_loader: Callable) -> Solved | None:
    """Fill the blank to reach ``raise_`` $M a year. None: out of reach (said here)."""
    e = r.edits[index]
    scorer, pop_years = scorer_loader(population)
    years = tuple(y for y in pop_years if y >= r.first_year)
    if not years:
        raise AskError(f"the population has no tax year from {r.first_year} on", EXIT_INVALID)
    goal = search.Goal(raise_, years, every_year=every_year)
    lever = ed.blank_lever(r.edits, index, r.first_year, r.name)
    base = ed.build(r.edits, r.first_year, r.name)
    affording = e["op"] == "eitc_percent"
    s = (search.afford if affording else search.solve)(scorer, base, lever, goal)
    measure = "in the worst year" if every_year else "a year on average"
    what = ed.blank_name(e)
    shown = f"{'-' if s.value < 0 else ''}${abs(s.value):,.1f}M"
    wanted = f"{'-' if raise_ < 0 else ''}${abs(raise_):,.1f}M"
    span = f"TY{years[0]}-{years[-1]}"
    print()
    if s.status == search.OUT_OF_REACH:
        print(f"Out of reach: no setting of {what} gets {wanted} {measure}, {span}. The best is "
              f"{_figure_text(e, s.setting)}, for {shown}. Nothing is scored.")
        return None
    if s.status == search.ALREADY:
        lead = (f"Even at {_figure_text(e, s.setting)}, the largest setting, the goal of {wanted} is met"
                if affording else
                f"The goal of {wanted} is already met with {what} at {_figure_text(e, s.setting)}, "
                "the lowest setting searched")
        print(f"{lead}: {shown} {measure}, {span}.")
    else:
        kind = "the most that stays within" if affording else "the figure that reaches"
        print(f"Solved {what}: {_figure_text(e, s.setting)}, {kind} {wanted} {measure}, {span}. "
              f"It gives {shown}.")
    print("By year, $M: " + ", ".join(f"{y} {v:,.1f}" for y, v in s.by_year.items()))
    return Solved(s.setting, s.spec, s.by_year, goal, lever, base, scorer, affording)


# --------------------------------------------------------------------------- scoring


def note_translation(r: Reading, filled: str | None, index: int | None, value: float | None) -> dict:
    """The reading in the shape ``note.py`` reads."""
    if r.path == TABLES_PATH:
        provisions = r.provisions
        notes = " ".join(x for x in (r.notes, " ".join(r.questions)) if x)
    else:
        blank = {"section": None, "blank": False, "approximate": False, "approximation": ""}
        provisions = []
        for i, e in enumerate(r.edits):
            p = {**blank, "summary": ed.describe(e, value if i == index else None), "modeled": True,
                 "spec_keys": ed.spec_keys(e), "applies_from_tax_year": r.first_year, "quote": e["quote"]}
            if i == index:
                p["filled"] = filled
            provisions.append(p)
        provisions += [{**blank, "summary": x["summary"], "modeled": False, "spec_keys": [],
                        "applies_from_tax_year": None, "quote": x["quote"]} for x in r.not_modeled]
        notes = [f"Open question: {q}" for q in r.questions]
        if r.warnings:
            notes.append(f"Figures in the text that no change uses: {', '.join(r.warnings)}.")
        if r.end_words:
            notes.append("The plan has no end date, but the text says: "
                         + "; ".join(f'"{w}"' for w in r.end_words) + ".")
        notes = " ".join(notes)
    scored = [p for p in provisions if p["modeled"] and not p["blank"]]
    exact = len(scored) == len(provisions) and not any(p.get("approximate") for p in scored)
    return {"name": r.name, "label": r.label, "verdict": "full" if exact else "partial",
            "provisions": provisions, "unscored_law": _unscored(r), "notes": notes, "problems": [], "model": r.model,
            "attempts": r.attempts, "bill_sha256": _sha256(r.text), "assumed": r.assumed, "filled": filled}


def _print_result(score: dict, first_year: int) -> None:
    five = score["five_year"]["total"]
    years = [y for y in score["years"] if y >= first_year]
    mid = sum(score["total"]["mid"][str(y)] for y in years) / len(years)
    ends = [five[k] for k in ("low", "mid", "high") if five[k] is not None]
    span = f"TY{years[0]}-{years[-1]}"
    print("\nChange in revenue vs current law (positive raises money), after behavioral response.")
    print(f"MID average a year, {span}: {signed(mid)} $M")
    print(f"Five-year total (MID): {signed(five['mid'])} $M")
    print(f"Five-year range, LOW to HIGH: {signed(min(ends))} to {signed(max(ends))} $M "
          f"(MID {'raises' if five['mid'] >= 0 else 'costs'} {millions(five['mid'])})")


def score_reading(r: Reading, out: Path, *, raise_: float | None, set_: float | None, every_year: bool,
                  population: str | None, scorer: Callable | None, scorer_loader: Callable | None,
                  reading_path: Path, title: str | None = None, no_pdf: bool = False,
                  no_stress: bool = False, home: Path | None = None) -> int:
    """Fill the blank if there is one, then write the spec, note, score and report, and print the link.

    ``home``: where the files will end up, when ``out`` is only where they are built (``refresh``). The run
    file is written last, so it exists only beside a complete report.
    """
    spec, filled, index, value, solved, goal = r.spec, None, None, None, None, None
    idx = ed.blank_indexes(r.edits) if r.path == EDITS_PATH else []
    if idx:
        index = idx[0]
        if set_ is not None:
            value, spec = set_, set_value(r, index, set_)
            how = "set with --set"
        else:
            solved = solve_value(r, index, raise_, every_year, population, scorer_loader or load_scorer)
            if solved is None:
                return EXIT_INVALID
            value, spec = solved.setting, solved.spec
            how = f"solved for --raise {raise_:g}" + (" --every-year" if every_year else "")
            goal = parts.solved_goal(r.edits[index], raise_, every_year, solved)
            if gl.sentence(goal):
                print(f"\nWARNING: {gl.sentence(goal)}")
                if goal["alternative"] and goal["alternative"]["setting"] is not None:
                    other = [str(reading_path), "--raise", f"{raise_:g}", "--every-year",
                             "--out", str(out / "every_year"), *(["--title", title] if title else [])]
                    print(f"To score that answer:\n  {parts.confirm_command(other, population)}")
        e = r.edits[index]
        filled = (f"{ed.blank_name(e)} is {_figure_text(e, value)}, filled by us ({how}), "
                  "not by the bill")
    label = r.label if filled is None else f"{r.label}; {_figure_text(r.edits[index], value)} filled by us"
    body = plain_spec({**spec, "name": r.name, "label": label[:200]})
    meta = {"source": "fiscal_notes ask", "text_sha256": _sha256(r.text), "model": r.model}
    if filled:
        meta["filled_by_us"] = {"what": ed.blank_name(r.edits[index]), "value": value, "how": how,
                                "note": "the text leaves this blank"}
    out.mkdir(parents=True, exist_ok=True)
    run_file(out, r.name).unlink(missing_ok=True)
    spec_path = out / f"{r.name}.spec.yaml"
    spec_path.write_text(_SPEC_COMMENT + yaml.safe_dump({**body, "metadata": meta}, sort_keys=False,
                                                        allow_unicode=True))
    scorer = scorer or functools.partial(score_spec_file, population_dir=population)
    score = scorer(spec_path)
    state = score["provenance"].get("population_state")
    if stale := freshness.sentence(state):
        print(f"\nWARNING: {stale} Scored anyway; rebuild with `{freshness.REBUILD}`.")
    if goal is None:
        by_year = {y: v for y, v in score["total"]["mid"].items() if int(y) >= r.first_year}
        words = parts.figure_words(r.edits[index], value) if index is not None else None
        goal = gl.unsolved(by_year, value, words)
    translation = {**note_translation(r, filled, index, value), "goal": goal}
    note_path, score_path = out / f"{r.name}.note.md", out / f"{r.name}.score.json"
    score_path.write_text(dumps(score))
    note_path.write_text(render_note(translation, score))
    _print_result(score, r.first_year)
    if filled:
        print(f"Note: {filled}.")
    if solved is None and gl.sentence(goal):
        print(f"\nWARNING: {gl.sentence(goal)}")
    link = simulator_link(body)
    stress = parts.stress_cases(solved) if solved is not None and not no_stress else None
    report_path, pdf_path = out / f"{r.name}.report.html", out / f"{r.name}.report.pdf"
    pdf_path.unlink(missing_ok=True)
    shown = {**translation, **parts.report_parts(r, index, value), "title": title,
             "date": dt.date.today().isoformat()}
    # What the page is made from, beside the score, so ``publish --public`` can prove a report's parts.
    (out / f"{r.name}.parts.json").write_text(json.dumps(
        {"translation": shown, "goal": goal, "stress": stress, "link": link}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    report_path.write_text(rp.render_report(shown, score, goal=goal, stress=stress, link=link), encoding="utf-8")
    written = [spec_path, score_path, note_path, report_path]
    failed = None if no_pdf else rp.write_pdf(report_path, pdf_path)
    if not no_pdf and failed is None:
        written.append(pdf_path)
    for p in written:
        print(f"wrote {p}")
    if failed:
        print(f"No PDF: {failed}")
    run_file(out, r.name).write_text(json.dumps({
        "version": RUN_VERSION,
        "reading": os.path.relpath(reading_path.resolve(), (home or out).resolve()),
        "reading_sha256": hashlib.sha256(reading_path.read_bytes()).hexdigest(),
        "raise": raise_, "set": set_, "every_year": every_year, "title": title, "no_pdf": no_pdf,
        "no_stress": no_stress,
        "population": str(Path(population).expanduser().resolve()) if population else None,
        "date": dt.date.today().isoformat(),
        "result": _result(r, score, goal, stress, title, index, value),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSimulator: {link}")
    return 0


# --------------------------------------------------------------------------- the flow


def _stop_reason(r: Reading, raise_: float | None, set_: float | None) -> tuple[str, int] | None:
    """Why this reading is not scored, if it is not, and the exit code."""
    wanted = raise_ is not None or set_ is not None
    if not r.modeled:
        return "Nothing to score.", EXIT_USAGE if wanted else 0
    if r.path == TABLES_PATH and r.blanks:
        return ("A blank amount cannot be solved by the whole-bill translator "
                f"({'; '.join(r.blanks)}). Nothing is scored."), EXIT_USAGE if wanted else 0
    if len(r.blanks) >= 2:
        return (f"{len(r.blanks)} figures are left blank: {'; '.join(r.blanks)}. Only one can be solved, "
                "so nothing is scored. Put a figure in all but one and run `ask` again."), \
            EXIT_USAGE if wanted else 0
    if not r.blanks and wanted:
        flag = "--raise" if raise_ is not None else "--set"
        extra = (" To find the rate that raises an amount with no blank, use "
                 "`python analyses/solve_policy.py`." if raise_ is not None else "")
        return f"{flag} fills a blank, and this text leaves none.{extra}", EXIT_USAGE
    if r.blanks and not wanted:
        return (f"The text leaves blank {r.blanks[0]}. Nothing is scored until you give --raise X "
                "($M a year to raise; negative: at most that much cost, for the EITC) or --set V."), 0
    return None


def proceed(r: Reading, out: Path, args, *, confirmed: bool, reading_path: Path,
            scorer: Callable | None, scorer_loader: Callable | None,
            isatty: Callable[[], bool], ask_yes: Callable[[str], str]) -> int:
    """After the reading is shown: stop, ask, or score."""
    stop = _stop_reason(r, args.raise_, args.set)
    if stop:
        message, code = stop
        print(f"\n{message}")
        if r.modeled and r.path == EDITS_PATH and len(r.blanks) == 1 and code == 0:
            print(f"  python -m fiscal_notes confirm {shlex.quote(str(reading_path))} --raise X"
                  "    (or --set V)")
        return code
    if not confirmed:
        if not isatty():
            cmd = ["python", "-m", "fiscal_notes", "confirm", str(reading_path)]
            if args.raise_ is not None:
                cmd += ["--raise", f"{args.raise_:g}"]
            if args.set is not None:
                cmd += ["--set", f"{args.set:g}"]
            if args.every_year:
                cmd.append("--every-year")
            if args.population:
                cmd += ["--population", args.population]
            if args.title:
                cmd += ["--title", args.title]
            cmd += [f for f, on in (("--no-pdf", args.no_pdf), ("--no-stress", args.no_stress)) if on]
            print(f"\nNot scored: no one has confirmed this reading. If it is right, run:\n  {shlex.join(cmd)}")
            return 0
        if ask_yes("\nScore this? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Not scored.")
            return 0
    try:
        return score_reading(r, out, raise_=args.raise_, set_=args.set, every_year=args.every_year,
                             population=args.population, scorer=scorer, scorer_loader=scorer_loader,
                             reading_path=reading_path, title=args.title, no_pdf=args.no_pdf,
                             no_stress=args.no_stress)
    except (ScoreError, ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return EXIT_INVALID


def _check_goal_flags(args) -> None:
    if args.raise_ is not None and args.set is not None:
        raise AskError("give --raise or --set, not both")
    if args.every_year and args.raise_ is None:
        raise AskError("--every-year goes with --raise")


def _source(args, fetcher: Callable | None, stdin) -> tuple[str, str | None]:
    """(the text, a line saying where it came from)."""
    if bool(args.bill) == bool(args.text_file):
        raise AskError("give a TEXT_FILE (or - for stdin), or --bill, not both")
    if args.draft and not args.bill:
        raise AskError("--draft goes with --bill")
    if args.bill:
        from fiscal_notes import hub

        year = args.year or dt.date.today().year
        fetcher = fetcher or hub.fetch_draft
        try:
            page = fetcher(year, args.bill.upper(), args.draft.upper())
        except (hub.FetchError, hub._lrt_fetch.DraftError) as e:
            raise AskError(str(e), EXIT_INVALID) from e
        default = "" if args.year else " (the default, this year; change with --year)"
        return page["text"], f"Fetched {args.bill.upper()} {args.draft.upper() or 'Introduced'}, " \
                             f"session year {year}{default}: {page['url']}"
    try:
        text = (stdin or sys.stdin).read() if args.text_file == "-" else Path(args.text_file).read_text()
    except (OSError, UnicodeError) as e:
        raise AskError(f"cannot read {args.text_file}: {e}") from e
    return text, None


def is_whole_bill(text: str) -> bool:
    """Whether the text opens with the header a fetched bill draft has."""
    from fiscal_notes.cli import _HEADER

    return bool(_HEADER.match(text.lstrip().splitlines()[0]))


def _wants_edits(readings: list[Reading]) -> bool:
    """A whole bill the translator found nothing in, or left a blank in: the edits path may do better."""
    return any(r.verdict == "out_of_scope" or any(p["blank"] for p in r.provisions) for r in readings)


def read_text(text: str, name: str, label: str, model: str, runner: Callable[[str], str],
              first_year: int | None = None) -> list[Reading]:
    """Two readings by the path that fits. A whole bill goes to the translator tested on real drafts; if it
    models nothing or leaves a blank and the bill restates no table, the edits path reads it too, and is
    used when it finds something."""
    tables = which_path(text) == TABLES_PATH
    if tables or (is_whole_bill(text) and first_year is None):
        whole = read_twice(TABLES_PATH, text, name, label, model, runner)
        if tables or not _wants_edits(whole):
            return whole
        edits = read_twice(EDITS_PATH, text, name, label, model, runner)
        return edits if any(r.modeled for r in edits) else whole
    return read_twice(EDITS_PATH, text, name, label, model, runner, first_year)


def _names(text: str, override: str | None) -> tuple[str, str]:
    from fiscal_notes.cli import _HEADER, parse_header

    first = text.lstrip().splitlines()[0]
    if _HEADER.match(first):
        header = parse_header(text)
        name, label = header["name"], header["label"]
    else:
        name = f"pasted_{_sha256(text)[:8]}"
        label = "Pasted language"
    if override is not None:
        if not _NAME.fullmatch(override):
            raise AskError("--name: lowercase letters, digits, '_' or '-', at most 64 characters")
        name = override
        label = override if label == "Pasted language" else label
    return name, label


def cmd_ask(args, runner: Callable[[str], str] | None = None, scorer: Callable | None = None,
            fetcher: Callable | None = None, *, scorer_loader: Callable | None = None,
            stdin=None, isatty: Callable[[], bool] | None = None,
            ask_yes: Callable[[str], str] = input) -> int:
    isatty = isatty or (lambda: sys.stdin.isatty() and sys.stdout.isatty())
    try:
        _check_goal_flags(args)
        lo, hi = FIRST_YEAR_RANGE
        if args.first_year is not None and not lo <= args.first_year <= hi:
            raise AskError(f"--first-year: a tax year from {lo} to {hi}")
        text, came_from = _source(args, fetcher, stdin)
        if not text.strip():
            raise AskError("the text is empty")
        name, label = _names(text, args.name)
        if which_path(text) == TABLES_PATH and args.first_year is not None:
            raise AskError("--first-year applies only to the edits path; this text restates the bracket tables")
        out = Path(args.out) if args.out else runs_dir() / "fiscal_notes" / "ask" / name
        if came_from:
            print(came_from)
        print("Reading the text twice.", flush=True)
        discard_outputs(out, name)
        runner = runner or functools.partial(tr.run_claude, model=args.model)
        try:
            a, b = read_text(text, name, label, args.model, runner, args.first_year)
        except tr.RunnerError as e:
            raise AskError(str(e), EXIT_INVALID) from e
        invalid = "invalid" in (a.verdict, b.verdict)
        diff = [] if invalid else differences(a, b)
        if invalid or diff:
            for i, r in enumerate((a, b), 1):
                print(f"\n----- reading {i} -----\n{render_reading(r)}")
            if invalid:
                print("\nA reading failed the checks, so nothing is scored.")
                return EXIT_INVALID
            print("\nThe two readings DISAGREE, so nothing is scored. What differs (reading 1 -> reading 2):")
            print("\n".join(f"  - {d}" for d in diff))
            return EXIT_DISAGREE
        r, notes = merge(a, b)
        print()
        print(render_reading(r, notes))
        reading_path = save_reading(r, out)
        print(f"\nReading saved: {reading_path}")
        return proceed(r, out, args, confirmed=args.yes, reading_path=reading_path, scorer=scorer,
                       scorer_loader=scorer_loader, isatty=isatty, ask_yes=ask_yes)
    except AskError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return e.code


def cmd_confirm(args, scorer: Callable | None = None, *, scorer_loader: Callable | None = None) -> int:
    """Score a saved reading. Running it is the yes; the model is not called again."""
    try:
        _check_goal_flags(args)
        path = Path(args.reading)
        r = load_reading(path)
        print(render_reading(r))
        out = Path(args.out) if args.out else path.parent
        return proceed(r, out, args, confirmed=True, reading_path=path, scorer=scorer,
                       scorer_loader=scorer_loader, isatty=lambda: False, ask_yes=input)
    except AskError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return e.code
