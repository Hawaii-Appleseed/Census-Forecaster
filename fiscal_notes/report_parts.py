"""What ``ask`` hands the report: the filled figure in words, the goal's two answers, the stress cases and
the reading's lists. Kept apart from ``ask.py``, which calls in here."""
from __future__ import annotations

import dataclasses
import re
import shlex

from tax_modeler.reform.income_tax_spec import IncomeTaxSpec
from tax_modeler.solve import search

from fiscal_notes import edits as ed
from fiscal_notes import goal as gl
from fiscal_notes import law

# --------------------------------------------------------------------------- a filled figure in words


def _is_top(e: dict) -> bool:
    """Whether the edit sets the top bracket's rate."""
    if e["op"] == "set_top_rate":
        return True
    if e["op"] != "income_over" or e.get("up_to"):
        return False
    floors = ed._thresholds(e)[0]
    return all(floors[fs] == ed.current_law()[0]["brackets"][fs][-1][0] for fs in ed.STATUSES)


def topic(e: dict) -> str:
    """A short name for what an edit changes."""
    if _is_top(e):
        return "Top rate"
    if e["op"] == "income_over":
        return f"Rate on income over {ed.money(ed._thresholds(e)[0][ed.SINGLE])} (single)"
    return {"add_points": "Bracket rates", "capital_gains_rate": "Capital gains rate", "eitc_percent": "State EITC",
            "food_excise": "Food/excise credit", "extend_act163": "Act 163 sunset",
            "standard_deduction": "Standard deduction", "personal_exemption": "Personal exemption"}[e["op"]]


def figure_words(e: dict, v: float) -> dict:
    """``name``, ``figure`` and ``plan`` (a noun phrase) for a filled blank."""
    if e["op"] == "add_points":
        figure, what = f"{v:+g} points", ed.blank_name(e).removeprefix("the points added ")
        return {"name": f"Points added {what}", "figure": figure, "plan": f"{figure} {what}"}
    figure = f"{v:g}%"
    if e["op"] == "eitc_percent":
        return {"name": "EITC, percent of the federal credit", "figure": figure,
                "plan": f"an EITC of {figure} of the federal credit"}
    name = topic(e)
    return {"name": name, "figure": figure, "plan": f"a {name[0].lower()}{name[1:]} of {figure}"}


# --------------------------------------------------------------------------- the goal


def solved_goal(edit: dict, raise_: float, every_year: bool, solved) -> dict:
    """The goal dict of a solved blank; an average that misses years also gets the every-year answer."""
    goal = gl.solved(raise_, every_year, solved.setting, figure_words(edit, solved.setting), solved.by_year)
    if not every_year and goal["missed"]:
        s = solved.again(dataclasses.replace(solved.goal, every_year=True))
        found = None if s.status == search.OUT_OF_REACH else s.setting
        goal["alternative"] = gl.alternative(found, figure_words(edit, s.setting), s.by_year)
    return goal


def confirm_command(args: list[str], population: str | None) -> str:
    cmd = ["python", "-m", "fiscal_notes", "confirm", *args]
    if population:
        cmd += ["--population", population]
    return shlex.join(cmd)


def gains_scorers(scorer) -> dict:
    """One scorer for each typical year's level of capital gains, as ``solve_policy.py stress`` builds them."""
    from tax_modeler.calibration.cg_anchor import typical_level_factors
    from tax_modeler.solve.scorer import Scorer

    return {str(y): Scorer(scorer.pop, scorer.credit_table, gains_level=f)
            for y, f in typical_level_factors().items()}


def stress_cases(solved) -> list[dict] | None:
    """``search.stress`` on the goal as solved; None, and said, when it cannot run."""
    try:
        rows = search.stress(gains_scorers(solved.scorer), solved.spec, solved.goal)
    except Exception as e:      # an extra section: whatever stops it, the estimate stands
        print(f"Stress cases not run ({type(e).__name__}: {e}); the report leaves that section out.")
        return None
    hit = sum(x["raises_$M"] >= solved.goal.amount for x in rows)
    print(f"Stress cases: the goal is reached in {hit} of {len(rows)} (cases, not a probability).")
    return rows


# --------------------------------------------------------------------------- the reading


def _plain(text: str) -> str:
    return re.sub(r"TY(\d{4})", r"tax year \1", text)


def bracket_rows(lines: list[str]) -> list[dict]:
    """``text_changes``' bracket lines as one row per threshold, naming the years only where they differ."""
    by_floor: dict[str, dict[str, tuple[str, str]]] = {}
    other = []
    for line in lines:
        m = re.fullmatch(r"(?:TY(\d{4}): )?joint bracket from (\$[\d,]+): (.*)", line)
        if not m:
            if "bracket" in line:
                other.append({"change": "Brackets", "current": "see the plan", "plan": _plain(line)})
            continue
        year, floor, change = m[1] or "", m[2], m[3]
        if change.startswith("new, "):
            pair = "no bracket", change.removeprefix("new, ")
        elif change.startswith("removed (was "):
            pair = change.removeprefix("removed (was ").rstrip(")"), "removed"
        else:
            pair = tuple(change.split(" -> ", 1))
        by_floor.setdefault(floor, {})[year] = pair

    def words(values: dict[str, str]) -> str:
        if len(set(values.values())) == 1:
            return next(iter(values.values()))
        return "; ".join(f"{v} from {year}" for year, v in values.items())

    rows = []
    for floor in sorted(by_floor, key=lambda f: int(f[1:].replace(",", ""))):
        years = by_floor[floor]
        only = f" (from {next(iter(years))} only)" if len(years) == 1 and "" not in years else ""
        rows.append({"change": f"Joint rate from {floor}{only}", "current": words({y: v[0] for y, v in years.items()}),
                     "plan": words({y: v[1] for y, v in years.items()})})
    return rows + other


def _cited(e: dict) -> str:
    """Current law for the edit, with its citation (``ask`` leaves the brackets' out)."""
    from fiscal_notes import ask

    said = _plain(ask._current_law(e))
    return f"{said} ({law.cite(law.BRACKETS)})" if e["op"] in ed.BRACKET_OPS else said


def _setting_rows(r) -> list[dict]:
    """The whole-bill translator's plan against current law, a row per setting."""
    from fiscal_notes import ask

    spec, base = IncomeTaxSpec.from_dict(r.spec), ask._law_spec(r.first_year)
    rows = bracket_rows(ask._versus_law(r.spec, r.first_year))
    if rows:
        rows[0]["current"] += f" ({law.cite(law.BRACKETS)})"
    for name, key in (("standard_deduction", None), ("personal_exemption", "amount"), ("capital_gains_rate", "rate"),
                      ("eitc_percent", "percent"), ("food_excise", "table")):
        value = getattr(spec, name)
        if value == getattr(base, name):
            continue
        edit = {"op": name, **(value if key is None else {key: value})}
        rows.append({"change": topic(edit), "current": _plain(ask._current_law(edit)), "plan": ed.describe(edit)})
    return [{**row, "filled": False, "quote": ""} for row in rows]


def report_parts(r, index: int | None, value: float | None) -> dict:
    """What the report shows from the reading ``r``, beside what the note uses."""
    from fiscal_notes import ask

    if r.path == ask.TABLES_PATH:
        changes = _setting_rows(r)
        not_modeled = [{"summary": p["summary"], "quote": p["quote"]} for p in r.provisions
                       if not p["modeled"] or p["blank"]]
        assumed = r.assumed + [f"Scored approximately: {p['approximation']}" for p in r.provisions
                               if p["modeled"] and p.get("approximate")]
        questions = [*r.questions, *([r.notes] if r.notes else [])]
    else:
        changes = [{"change": topic(e), "current": _cited(e),
                    "plan": ed.describe(e, value if i == index else None), "filled": i == index,
                    "quote": e["quote"]} for i, e in enumerate(r.edits)]
        not_modeled, assumed, questions = r.not_modeled, list(r.assumed), list(r.questions)
        if r.warnings:
            questions.append(f"Figures in the text that no change uses: {', '.join(r.warnings)}.")
        if r.end_words:
            questions.append("The plan has no end date, but the text says: "
                             + "; ".join(f'"{w}"' for w in r.end_words) + ".")
    return {"changes": changes, "not_modeled": not_modeled, "assumed": assumed, "questions": questions}
