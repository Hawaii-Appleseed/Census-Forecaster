"""``ask-eval``: run the real reader over ``tests/fiscal_notes/ask_cases.yaml``, whose answers were written by
hand from current law. The count that must be zero is WRONG WITHOUT WARNING: a plan that differs from the hand
answer with no problem, question or warning to stop a person."""
from __future__ import annotations

import functools
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from fiscal_notes import ask
from fiscal_notes import edits as ed
from fiscal_notes import translator as tr

REPO = Path(__file__).resolve().parents[1]
CASES_PATH = REPO / "tests" / "fiscal_notes" / "ask_cases.yaml"
RESPONSES_DIR = REPO / "tests" / "fiscal_notes" / "responses_ask"
CORRECT, ASKED, WRONG = "correct", "asked", "WRONG WITHOUT WARNING"
AT_ONCE = 3
_PROBE = {"eitc_percent": 99.5}
PROBE = 19.5


def load_cases() -> dict[str, dict]:
    return {c["name"]: c for c in yaml.safe_load(CASES_PATH.read_text())}


def case_text(case: dict) -> str:
    return (REPO / case["text_file"]).read_text() if "text_file" in case else case["text"]


def expected_schedules(diff: dict, year: int) -> dict[str, dict[float, float]]:
    """Current law in ``year`` with the case's differences applied: {status: {floor: rate}}."""
    law = [v for v in ed.current_law() if v["from"] <= year][-1]["brackets"]
    start = max((y for y in diff if y <= year), default=None)
    out = {fs: {float(f): float(r) for f, r in rows} for fs, rows in law.items()}
    for fs, changes in (diff.get(start) or {}).items():
        for floor, rate in changes.items():
            if rate is None:
                del out[fs][float(floor)]
            else:
                out[fs][float(floor)] = PROBE if rate == ed.BLANK else float(rate)
    return out


def mismatches(expect: dict, r: ask.Reading) -> list[str]:
    """How a reading's plan differs from the hand-written one (empty: it matches)."""
    values = {i: _PROBE.get(r.edits[i]["op"], PROBE) for i in ed.blank_indexes(r.edits)}
    spec = ed.build(r.edits, r.first_year, r.name, values)
    s = ask.IncomeTaxSpec.from_dict(spec)
    out = []
    for year in (2027, 2029):
        y = max(year, expect.get("first_year", s.first_year))
        got = s.brackets_for_year(y)
        if got is None:
            law = [v for v in ed.current_law() if v["from"] <= y][-1]["brackets"]
            got = law
        got = {fs: {float(f): float(rate) for f, rate in rows} for fs, rows in got.items()}
        want = expected_schedules(expect.get("brackets", {}), y)
        out += [f"TY{y} {fs} brackets" for fs in want if got[fs] != want[fs]]
    for attr in ("capital_gains_rate", "eitc_percent", "food_excise", "standard_deduction", "personal_exemption"):
        want = expect.get(attr)
        if want == ed.BLANK:
            want = 99.5 if attr == "eitc_percent" else PROBE
        got = getattr(s, attr)
        if got != want:
            out.append(f"{attr}: {got} instead of {want}")
    if "first_year" in expect and s.first_year != expect["first_year"]:
        out.append(f"first year {s.first_year} instead of {expect['first_year']}")
    if "first_year" not in expect and s.first_year != 2027:
        out.append(f"first year {s.first_year} instead of 2027")
    if len(values) != expect.get("blanks", 0):
        out.append(f"{len(values)} blanks instead of {expect.get('blanks', 0)}")
    if expect.get("not_modeled") and not r.not_modeled:
        out.append("nothing listed as not modeled")
    if "assumed" in expect and not any(expect["assumed"] in a for a in r.assumed):
        out.append("the assumption is not stated")
    return out


def classify(expect: dict, readings: list[ask.Reading]) -> tuple[str, str]:
    """(outcome, why) for one run: the two readings of one case."""
    invalid = [r for r in readings if r.verdict == "invalid"]
    stop_expected = expect["outcome"] == "stop"
    if invalid:
        why = "invalid: " + "; ".join(invalid[0].problems)
        return (CORRECT if stop_expected else ASKED), why
    diff = ask.differences(*readings)
    if diff:
        return (CORRECT if stop_expected else ASKED), "the readings disagree: " + "; ".join(diff)
    r = readings[1] if len(readings[1].not_modeled) > len(readings[0].not_modeled) else readings[0]
    questions = [q for reading in readings for q in reading.questions]
    if not r.modeled:
        if expect["outcome"] == "nothing":
            return CORRECT, ""
        if stop_expected and (questions or r.not_modeled):
            return CORRECT, ""
        warned = questions or r.warnings or r.not_modeled
        return (ASKED if warned else WRONG), "nothing modeled"
    if stop_expected:
        return WRONG, "a plan was produced: " + "; ".join(ed.describe(e) for e in r.edits)
    why = ["a plan where nothing should be modeled: " + "; ".join(ed.describe(e) for e in r.edits)] \
        if expect["outcome"] == "nothing" else mismatches(expect, r)
    if not why:
        return CORRECT, ""
    warned = questions or r.warnings
    return (ASKED if warned else WRONG), "; ".join(why)


def run_case(case: dict, model: str, runner: Callable[[str], str]) -> list[ask.Reading]:
    text = case_text(case)
    return ask.read_twice(ask.EDITS_PATH, text, case["name"], case["name"], model, runner)


def cmd_ask_eval(args, runner: Callable[[str], str] | None = None) -> int:
    cases = load_cases()
    unknown = sorted(set(args.case or []) - set(cases))
    if unknown:
        print(f"ERROR: unknown case {unknown}; known: {sorted(cases)}")
        return 2
    names = args.case or list(cases)
    runner = runner or functools.partial(tr.run_claude, model=args.model)
    gate = threading.Semaphore(AT_ONCE)

    def limited(prompt: str) -> str:
        with gate:
            return runner(prompt)

    def one(job: tuple[str, int]):
        name, n = job
        try:
            readings = run_case(cases[name], args.model, limited)
        except tr.RunnerError as e:
            return name, n, None, f"the model call failed: {e}", None
        outcome, why = classify(cases[name]["expect"], readings)
        print(f"  {name} run {n}: {outcome}" + (f" ({why})" if why else ""), flush=True)
        return name, n, outcome, why, readings

    jobs = [(name, n) for n in range(1, args.repeat + 1) for name in names]
    with ThreadPoolExecutor(max_workers=AT_ONCE) as pool:
        done = list(pool.map(one, jobs))
    totals: Counter = Counter()
    print(f"\n| case | {CORRECT} | {ASKED} | {WRONG} | call failed |\n|---|---|---|---|---|")
    notes = []
    for name in names:
        runs = [d for d in done if d[0] == name]
        c = Counter(d[2] or "failed" for d in runs)
        totals.update(c)
        print(f"| {name} | {c[CORRECT]} | {c[ASKED]} | {c[WRONG]} | {c['failed']} |")
        notes += [f"  {name} run {d[1]}: {d[2] or 'failed'}: {d[3]}" for d in runs if d[2] != CORRECT]
        if args.record:
            # one answer: a correct run when there is one
            best = sorted((d for d in runs if d[4]), key=lambda d: d[2] != CORRECT)
            if best:
                RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
                expect = cases[name]["expect"]
                pick = best[0][4][0]
                if expect["outcome"] == "stop":
                    pick = next((r for r in best[0][4] if r.verdict == "invalid" or not r.modeled), pick)
                (RESPONSES_DIR / f"{name}.json").write_text(pick.response.strip() + "\n")
    print(f"| total | {totals[CORRECT]} | {totals[ASKED]} | {totals[WRONG]} | {totals['failed']} |")
    if notes:
        print("\nNot correct:", *notes, sep="\n")
    return 1 if totals[WRONG] or totals["failed"] else 0
