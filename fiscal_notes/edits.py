"""The edits path: the LLM names changes to current law, and code applies and checks them.

For language that does not restate the bracket tables ("raise the top rate by one point"). The model
returns operations holding only figures the text states; :func:`build` applies them, in order, to current
law (with the solver's levers where one fits), and :func:`check` refuses anything the text does not
support. A figure the text leaves blank is ``"BLANK"``: it is left out of the spec until a person says what
revenue to reach or what value to use (:func:`blank_lever`).

Pure functions; the LLM runner is passed in.
"""
from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tax_modeler.errors import ConfigError
from tax_modeler.reform.income_tax_spec import FIRST_YEAR_RANGE, SPEC_STATUSES, IncomeTaxSpec
from tax_modeler.solve.levers import CG_CURRENT_LAW, LEVERS, TOP_RATE_LIMIT, Lever

from fiscal_notes import figures as fg
from fiscal_notes.translator import _FENCE, TranslationError, retry_prompt, run_claude

PROMPT_PATH = Path(__file__).with_name("prompt_edits.md")
BLANK = "BLANK"
STATUSES = tuple(SPEC_STATUSES)
SINGLE, HOH, JOINT = STATUSES
#: Act 24's thresholds as multiples of the single filer's.
RATIO = {SINGLE: 1.0, HOH: 1.5, JOINT: 2.0}
STATUS_WORDS = {SINGLE: "single", HOH: "head of household", JOINT: "joint"}
#: op -> the key holding its rate, points or percent figure (the one that may be BLANK).
FIGURE_KEY = {"set_top_rate": "rate", "add_points": "points", "income_over": "rate",
              "capital_gains_rate": "rate", "eitc_percent": "percent"}
BRACKET_OPS = ("set_top_rate", "add_points", "income_over")
_KEYS = {"set_top_rate": {"rate"}, "add_points": {"to", "points"}, "income_over": {"floors", "rate"},
         "capital_gains_rate": {"rate"}, "eitc_percent": {"percent"}, "food_excise": {"table"},
         "extend_act163": {"credits"}, "standard_deduction": set(STATUSES), "personal_exemption": {"amount"}}
_OPTIONAL = {"add_points": {"n", "floors"}, "income_over": {"up_to"}}
_SECTIONS = {"eitc": "235-55.75", "food_excise": "235-55.85"}
MAX_EDITS = 20


class EditError(ValueError):
    """An edit cannot be applied to current law; the message is a problem for the person."""


# --------------------------------------------------------------------------- prompt and parsing


def build_prompt(text: str) -> str:
    return f"{PROMPT_PATH.read_text().rstrip()}\n\n## The text\n\n{text.strip()}\n"


def parse_edits(raw: str) -> dict:
    """Parse and structurally validate the model's JSON answer."""
    body = raw.strip()
    m = _FENCE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise TranslationError(f"response is not valid JSON: {e}") from e
    want = {"first_year", "edits", "not_modeled", "questions"}
    if not isinstance(data, dict) or set(data) != want:
        raise TranslationError(f"response must be a JSON object with exactly the keys {sorted(want)}")
    fy = data["first_year"]
    if fy is not None and (isinstance(fy, bool) or not isinstance(fy, int)):
        raise TranslationError(f"first_year must be an integer or null, got {fy!r}")
    if not isinstance(data["questions"], list) or not all(isinstance(q, str) for q in data["questions"]):
        raise TranslationError("questions must be a list of strings")
    nm = data["not_modeled"]
    if not isinstance(nm, list) or not all(
            isinstance(x, dict) and set(x) == {"summary", "quote"} and all(isinstance(v, str) for v in x.values())
            for x in nm):
        raise TranslationError("not_modeled must be a list of {summary, quote}")
    eds = data["edits"]
    if not isinstance(eds, list) or len(eds) > MAX_EDITS:
        raise TranslationError(f"edits must be a list of at most {MAX_EDITS}")
    for i, e in enumerate(eds):
        _shape(e, f"edits[{i}]")
    return data


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _ranged(v: Any, what: str, lo: float, hi: float, *, lo_open: bool = False, hi_open: bool = False) -> None:
    if not _is_num(v) or not (lo < v if lo_open else lo <= v) or not (v < hi if hi_open else v <= hi):
        raise TranslationError(f"{what} must be a number from {lo:g} to {hi:g}, got {v!r}")


def _floors_shape(v: Any, what: str) -> None:
    if not isinstance(v, dict) or not v:
        raise TranslationError(f"{what} must be an object of thresholds by filing status, or {{every_filer: F}}")
    if "every_filer" in v:
        if set(v) != {"every_filer"}:
            raise TranslationError(f"{what}: give every_filer alone, or the statuses")
    elif set(v) - set(STATUSES):
        raise TranslationError(f"{what} has unknown keys {sorted(set(v) - set(STATUSES))}")
    stated = {k: x for k, x in v.items() if x is not None}
    if not stated:
        raise TranslationError(f"{what} states no threshold")
    for k, x in stated.items():
        _ranged(x, f"{what}.{k}", 0.0, 1e10, lo_open=True)


def _shape(e: Any, where: str) -> None:
    if not isinstance(e, dict) or e.get("op") not in _KEYS:
        raise TranslationError(f"{where}: op must be one of {sorted(_KEYS)}")
    op = e["op"]
    if not isinstance(e.get("quote"), str):
        raise TranslationError(f"{where}: needs a quote")
    missing = _KEYS[op] - set(e)
    extra = set(e) - _KEYS[op] - _OPTIONAL.get(op, set()) - {"op", "quote"}
    if missing or extra:
        raise TranslationError(f"{where} ({op}): missing {sorted(missing)}, unexpected {sorted(extra)}")
    key = FIGURE_KEY.get(op)
    if key and e[key] != BLANK and not (op == "capital_gains_rate" and e[key] == "ordinary"):
        if op == "add_points":
            _ranged(e[key], f"{where}.points", -20.0, 20.0)
            if e[key] == 0:
                raise TranslationError(f"{where}.points is zero")
        elif op == "eitc_percent":
            _ranged(e[key], f"{where}.percent", 0.0, 100.0)
        else:
            _ranged(e[key], f"{where}.{key}", 0.0, 100.0, hi_open=True)
    if op == "add_points":
        to = e["to"]
        if to not in ("top", "top_n", "all", "over"):
            raise TranslationError(f"{where}.to must be top, top_n, all or over")
        if to == "top_n":
            n = e.get("n")
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 11:
                raise TranslationError(f"{where}.n must be a whole number from 1 to 11")
        if to == "over":
            _floors_shape(e.get("floors"), f"{where}.floors")
        elif e.get("floors") is not None:
            raise TranslationError(f"{where}: floors is only for to=over")
    if op == "income_over":
        _floors_shape(e["floors"], f"{where}.floors")
        if e.get("up_to") is not None:
            _floors_shape(e["up_to"], f"{where}.up_to")
    if op == "food_excise" and e["table"] not in ("act163", "pre_act163"):
        raise TranslationError(f"{where}.table must be act163 or pre_act163")
    if op == "extend_act163":
        c = e["credits"]
        if not isinstance(c, list) or not c or set(c) - set(_SECTIONS):
            raise TranslationError(f"{where}.credits must list eitc and/or food_excise")
    if op == "standard_deduction":
        for fs in STATUSES:
            _ranged(e[fs], f"{where}.{fs}", 0.0, 1e7)
    if op == "personal_exemption":
        _ranged(e["amount"], f"{where}.amount", 0.0, 1e6)


# --------------------------------------------------------------------------- filing statuses


def money(v: float) -> str:
    return f"${v:,.0f}" if float(v).is_integer() else f"${v:,.2f}"


def fill_floors(floors: dict, what: str = "threshold") -> tuple[dict[str, float], list[str]]:
    """A threshold for every filing status, and the assumptions made to get there."""
    if "every_filer" in floors:
        v = float(floors["every_filer"])
        return dict.fromkeys(STATUSES, v), [
            f"The text names no filing status: the same {money(v)} {what} is used for every status."]
    stated = {fs: float(floors[fs]) for fs in STATUSES if floors.get(fs) is not None}
    out, notes = dict(stated), []
    for fs in STATUSES:
        if fs in stated:
            continue
        from_each = {src: round(v * RATIO[fs] / RATIO[src], 2) for src, v in stated.items()}
        if max(from_each.values()) - min(from_each.values()) > 1.0:
            raise EditError(
                f"the {what} for {STATUS_WORDS[fs]} filers is not stated, and the stated ones do not agree on it "
                f"({', '.join(f'{STATUS_WORDS[s]} implies {money(v)}' for s, v in from_each.items())})")
        src = SINGLE if SINGLE in from_each else next(iter(from_each))
        out[fs] = from_each[src]
        notes.append(f"The {what} for {STATUS_WORDS[fs]} filers is not stated: taken as {money(out[fs])}, "
                     f"{RATIO[fs] / RATIO[src]:.4g} times the {STATUS_WORDS[src]} figure, as Act 24 sets the statuses.")
    return {fs: out[fs] for fs in STATUSES}, notes


def _thresholds(e: dict) -> tuple[dict[str, float] | None, dict[str, float] | None, list[str]]:
    """(floors, up_to, assumptions) of a bracket edit, filled for every status."""
    floors = up_to = None
    notes: list[str] = []
    if e.get("floors"):
        floors, notes = fill_floors(e["floors"])
    if e.get("up_to"):
        up_to, more = fill_floors(e["up_to"], "upper limit")
        notes += more
        for fs in STATUSES:
            if up_to[fs] <= floors[fs]:
                raise EditError(f"the upper limit {money(up_to[fs])} for {STATUS_WORDS[fs]} filers is not above "
                                f"the threshold {money(floors[fs])}")
    return floors, up_to, notes


def by_status(values: dict[str, float]) -> str:
    if len(set(values.values())) == 1:
        return f"{money(values[SINGLE])} (every filing status)"
    return " / ".join(f"{money(values[fs])} {STATUS_WORDS[fs]}" for fs in STATUSES)


# --------------------------------------------------------------------------- applying


@functools.cache
def _current_law_json() -> str:
    from tax_modeler.simulator.presets import current_law_vintages

    return json.dumps(current_law_vintages())


def current_law() -> list[dict]:
    """Current law's bracket vintages (TY2027 and TY2029), a fresh copy."""
    return json.loads(_current_law_json())


def vintages(spec: dict) -> list[dict]:
    """The spec's bracket vintages, or current law's in force from its first year."""
    d = IncomeTaxSpec.from_dict(spec).to_dict()
    it, first = d["income_tax"], d["first_year"]
    if "bracket_vintages" in it:
        return it["bracket_vintages"]
    if it["brackets"] != "current_law":
        return [{"from": first, "brackets": it["brackets"]}]
    law = current_law()
    started = [v for v in law if v["from"] <= first][-1]
    return [{**started, "from": first}] + [v for v in law if v["from"] > first]


def rate_at(rows: list[list[float]], income: float) -> float:
    """The rate on the dollar just above ``income``."""
    return [r for f, r in rows if f <= income][-1]


def rates_between(rows: list[list[float]], floor: float, up_to: float | None) -> list[float]:
    """Every rate in force somewhere above ``floor`` (and below ``up_to``)."""
    return [rate_at(rows, floor)] + [r for f, r in rows if f > floor and (up_to is None or f < up_to)]


def _split(rows: list[list[float]], floor: float) -> list[list[float]]:
    if any(f == floor for f, _ in rows):
        return rows
    return sorted([*rows, [floor, rate_at(rows, floor)]])


def _income_over(rows, floor: float, up_to: float | None, rate: float, status: str) -> list[list[float]]:
    if up_to is None:
        inside = [r for f, r in rows if f < floor][-1:] + [r for f, r in rows if f > floor]
        higher = [r for r in inside if r > rate + 1e-9]
        if higher:
            raise EditError(
                f"current law already taxes {STATUS_WORDS[status]} income above {money(floor)} at up to "
                f"{max(higher):g}%, more than {rate:g}%: where does the {rate:g}% bracket end?")
        kept = [row for row in rows if row[0] < floor]
        return [*kept, [floor, rate]]
    resume = rate_at(rows, up_to)
    kept = [row for row in rows if row[0] < floor or row[0] > up_to]
    return sorted([*kept, [floor, rate], [up_to, resume]])


def _targets(e: dict, rows: list, floors: dict | None, status: str) -> tuple[list, list[int]]:
    """The rows (split where needed) and the indexes an ``add_points`` edit raises."""
    if e["to"] == "over":
        rows = _split(rows, floors[status])
        return rows, [i for i, (f, _) in enumerate(rows) if f >= floors[status]]
    n = {"top": 1, "all": len(rows), "top_n": e.get("n")}[e["to"]]
    if n > len(rows):
        raise EditError(f"there are only {len(rows)} {STATUS_WORDS[status]} brackets, not {n}")
    return rows, list(range(len(rows) - n, len(rows)))


def apply_edit(spec: dict, e: dict, value: float | None = None) -> dict:
    """``spec`` with one edit applied. ``value`` fills the edit's BLANK."""
    op = e["op"]
    key = FIGURE_KEY.get(op)
    figure = None
    if key:
        figure = value if e[key] == BLANK else e[key]
        if figure is None:
            return spec                      # a blank: left out until filled
    if op == "set_top_rate":
        return LEVERS["top_rate"].apply(spec, figure)
    if op == "capital_gains_rate" and figure != "ordinary":
        return LEVERS["capital_gains_rate"].apply(spec, figure)
    if op == "eitc_percent":
        return LEVERS["eitc_percent"].apply(spec, figure)
    d = IncomeTaxSpec.from_dict(spec).to_dict()
    if op == "capital_gains_rate":
        d["income_tax"]["capital_gains_rate"] = "ordinary"
    elif op in ("food_excise", "extend_act163"):
        credits = d.setdefault("credits", {})
        if op == "food_excise":
            credits["food_excise"] = e["table"]
        else:
            if "eitc" in e["credits"]:
                credits["eitc_percent"] = 40.0
            if "food_excise" in e["credits"]:
                credits["food_excise"] = "act163"
    elif op == "standard_deduction":
        d["income_tax"]["standard_deduction"] = {fs: float(e[fs]) for fs in STATUSES}
    elif op == "personal_exemption":
        d["income_tax"]["personal_exemption"] = float(e["amount"])
    else:                                    # add_points, income_over
        floors, up_to, _ = _thresholds(e)
        out = vintages(d)
        for v in out:
            for fs, rows in v["brackets"].items():
                if op == "income_over":
                    rows = _income_over(rows, floors[fs], up_to[fs] if up_to else None, float(figure), fs)
                else:
                    rows, hit = _targets(e, rows, floors, fs)
                    for i in hit:
                        rows[i] = [rows[i][0], round(rows[i][1] + float(figure), 6)]
                v["brackets"][fs] = rows
        d["income_tax"].pop("brackets", None)
        d["income_tax"]["bracket_vintages"] = out
    return d


def build(edits: list[dict], first_year: int, name: str, values: dict[int, float] | None = None) -> dict:
    """The spec the edits make of current law. ``values``: edit index -> the figure filling its blank."""
    spec: dict = {"name": name, "first_year": first_year, "income_tax": {}}
    for i, e in enumerate(edits):
        spec = apply_edit(spec, e, (values or {}).get(i))
    return IncomeTaxSpec.from_dict(spec).to_dict()


def blank_indexes(edits: list[dict]) -> list[int]:
    return [i for i, e in enumerate(edits) if e["op"] in FIGURE_KEY and e[FIGURE_KEY[e["op"]]] == BLANK]


# --------------------------------------------------------------------------- words


def _points(p: float) -> str:
    return f"{abs(p):g} point{'' if abs(p) == 1 else 's'}"


def blank_name(e: dict) -> str:
    """What the blank in this edit is for."""
    op = e["op"]
    if op == "capital_gains_rate":
        return "the capital gains rate"
    if op == "set_top_rate":
        return "the top bracket rate"
    if op == "eitc_percent":
        return "the EITC's percent of the federal credit"
    if op == "income_over":
        return f"the rate on income over {by_status(_thresholds(e)[0])}"
    where = {"top": "to the top bracket", "top_n": f"to the top {e.get('n')} brackets", "all": "to every bracket"}
    if e["to"] == "over":
        return f"the points added to rates on income over {by_status(_thresholds(e)[0])}"
    return f"the points added {where[e['to']]}"


def describe(e: dict, value: float | None = None) -> str:
    """One sentence: what the model will do."""
    op = e["op"]
    key = FIGURE_KEY.get(op)
    figure = e[key] if key else None
    if figure == BLANK:
        if value is None:
            what = blank_name(e)
            return f"{what[0].upper()}{what[1:]} is left blank in the text."
        figure = value
    if op == "set_top_rate":
        return f"Set the top bracket rate to {figure:g}% for every filing status."
    if op == "capital_gains_rate":
        return ("Tax net long-term capital gains as ordinary income (no alternative rate)." if figure == "ordinary"
                else f"Cap the tax on net long-term capital gains at {figure:g}%.")
    if op == "eitc_percent":
        return f"Set the state EITC to {figure:g}% of the federal credit."
    if op == "food_excise":
        return "Use Act 163's food/excise credit table." if e["table"] == "act163" \
            else "Use the food/excise credit table from before Act 163."
    if op == "extend_act163":
        kept = [w for c, w in (("eitc", "EITC at 40% of the federal credit"),
                               ("food_excise", "larger food/excise credit table")) if c in e["credits"]]
        return f"Keep Act 163's {' and '.join(kept)} after its sunset."
    if op == "standard_deduction":
        return f"Set the standard deduction to {by_status({fs: e[fs] for fs in STATUSES})}, every year."
    if op == "personal_exemption":
        return f"Set the personal exemption to {money(e['amount'])}."
    floors, up_to, _ = _thresholds(e)
    if op == "income_over":
        upper = f", up to {by_status(up_to)}" if up_to else ""
        return f"Tax income over {by_status(floors)}{upper} at {figure:g}%."
    where = {"top": "the top bracket", "top_n": f"the top {e.get('n')} brackets", "all": "every bracket"}
    target = where.get(e["to"]) or f"the rates on income over {by_status(floors)}"
    return (f"Add {_points(figure)} to {target}." if figure > 0 else f"Take {_points(figure)} off {target}.")


def spec_keys(e: dict) -> list[str]:
    op = e["op"]
    if op in BRACKET_OPS:
        return ["income_tax.bracket_vintages"]
    if op == "extend_act163":
        return [f"credits.{'eitc_percent' if c == 'eitc' else c}" for c in e["credits"]]
    if op == "eitc_percent":
        return ["credits.eitc_percent"]
    if op == "food_excise":
        return ["credits.food_excise"]
    return [f"income_tax.{op}"]


# --------------------------------------------------------------------------- checks


@dataclass
class EditCheck:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    end_words: list[str] = field(default_factory=list)       # wording that may end the change
    assumed: list[str] = field(default_factory=list)
    spec: dict | None = None                 # None: nothing modeled, or invalid
    first_year: int = FIRST_YEAR_RANGE[0]
    data: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if self.problems:
            return "invalid"
        if not self.data.get("edits"):
            return "out_of_scope"
        return "partial" if self.data.get("not_modeled") else "full"


def first_year_of(said: int | None, override: int | None, text: str) -> tuple[int, str | None]:
    """The first tax year to model, and the assumption made if it is not the text's own."""
    lo, hi = FIRST_YEAR_RANGE
    if override is not None:
        stated = f"the text says {said}" if said is not None else "the text gives none"
        return override, (f"First tax year {override}, set with --first-year ({stated})."
                          if override != said else None)
    if said is None:
        dates = sorted(set(re.findall(r"December\s+31,?\s+\d{4}", text, re.IGNORECASE)))
        seen = f" (it mentions {'; '.join(dates)})" if dates else ""
        return lo, f"No first tax year was read from the text{seen}: modeled from {lo}."
    if said < lo:
        return lo, f"The text starts it in tax year {said}; the model starts at {lo}, so it is modeled from {lo}."
    if said > hi:
        return lo, (f"The text starts it in tax year {said}, past the model's last year ({hi}) and likely a "
                    f"placeholder: modeled from {lo}.")
    return said, None


def _stated_figures(e: dict) -> list[tuple[str, float]]:
    """The figures the model says the text states, in this edit."""
    op = e["op"]
    out: list[tuple[str, float]] = []
    key = FIGURE_KEY.get(op)
    if key and _is_num(e[key]):
        out.append(("percent", abs(float(e[key]))))
    for block in ("floors", "up_to"):
        for v in (e.get(block) or {}).values():
            if v is not None:
                out.append(("dollar", float(v)))
    if op == "standard_deduction":
        out += [("dollar", float(e[fs])) for fs in STATUSES]
    if op == "personal_exemption":
        out.append(("dollar", float(e["amount"])))
    return out


def _current_values(e: dict) -> set[tuple[str, float]]:
    """Current law's own figures for the thing this edit changes."""
    from tax_modeler.config.tax_system_config import TaxCalculator
    from tax_modeler.reform.income_tax_spec import current_law_system

    op = e["op"]
    law = current_law()
    pct: set[float] = set()
    dollars: set[float] = set()
    if op == "set_top_rate":
        pct = {rows[-1][1] for v in law for rows in v["brackets"].values()}
    elif op in ("add_points", "income_over"):
        floors, _, _ = _thresholds(e)
        for v in law:
            for fs, rows in v["brackets"].items():
                if op == "income_over":
                    pct |= set(rates_between(rows, floors[fs], None))
                else:
                    split, hit = _targets(e, rows, floors, fs)
                    pct |= {split[i][1] for i in hit}
    elif op == "capital_gains_rate":
        pct = {CG_CURRENT_LAW}
    elif op in ("eitc_percent", "extend_act163"):
        pct = {20.0, 40.0}
    elif op == "standard_deduction":
        calc = TaxCalculator()
        dollars = {float(calc.standard_deduction_for(current_law_system(y), SPEC_STATUSES[fs]))
                   for y in range(2027, 2032) for fs in STATUSES}
    elif op == "personal_exemption":
        dollars = {float(current_law_system(2027).personal_exemption)}
    return {("percent", v) for v in pct} | {("dollar", v) for v in dollars}


_UP = re.compile(r"\b(?:increas\w*|rais\w*|add(?:s|ed|ing|itional)?|higher|up|plus)\b", re.IGNORECASE)
_DOWN = re.compile(r"\b(?:decreas\w*|reduc\w*|lower\w*|cut\w*|subtract\w*|down|less|minus)\b", re.IGNORECASE)
#: wording that ends a change; the spec has no end date
_ENDS = re.compile(r"\b(?:sunset\w*|expir\w*|temporar\w*|shall be repealed on|(?:is|be) repealed on|through (?:tax(?:able)? years? )?"
                   r"(?:december 31,? )?20\d\d|until|beginning before|ending before|"
                   r"tax(?:able)? years? 20\d\d (?:and|to|through) 20\d\d)\b", re.IGNORECASE)


def _wrong_way(e: dict, quote: str) -> bool:
    """An ``add_points`` whose sign goes against the only direction its quote gives."""
    if e["op"] != "add_points" or e["points"] == BLANK:
        return False
    up, down = bool(_UP.search(quote)), bool(_DOWN.search(quote))
    return up != down and up != (e["points"] > 0)


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < b and a < end for a, b in spans)


def _changed_twice(edits: list[dict]) -> list[str]:
    seen: dict[str, Any] = {}
    out = []
    for e in edits:
        op = e["op"]
        targets: list[tuple[str, Any]] = []
        if op in ("set_top_rate", "capital_gains_rate", "eitc_percent"):
            targets = [(op, e[FIGURE_KEY[op]])]
        elif op == "food_excise":
            targets = [(op, e["table"])]
        elif op == "extend_act163":
            targets = [("eitc_percent" if c == "eitc" else c, 40.0 if c == "eitc" else "act163")
                       for c in e["credits"]]
        elif op in ("standard_deduction", "personal_exemption"):
            targets = [(op, json.dumps(e, sort_keys=True))]
        elif op == "income_over":
            targets = [(f"income_over {json.dumps(e['floors'], sort_keys=True)}", e["rate"])]
        elif op == "add_points":
            targets = [(f"add_points {e['to']} {json.dumps(e.get('floors'), sort_keys=True)}", e["points"])]
        for key, val in targets:
            if key in seen and (seen[key] != val or key.startswith("add_points")):
                out.append(f"the same setting is changed twice ({key.split()[0]}): figures that differ by tax year "
                           "or group cannot be expressed; list them as not modeled")
            seen[key] = val
    return sorted(set(out))


def check(data: dict, text: str, name: str, first_year_override: int | None = None) -> EditCheck:
    """Run every deterministic check on a parsed answer and apply its edits."""
    full = fg.collapse(text)
    live = fg.mask_repealed(full)
    found = fg.figures(live)
    edits, not_modeled = data["edits"], data["not_modeled"]
    res = EditCheck(data=data)
    problems = res.problems

    spans: list[tuple[int, int]] = []        # where each edit's quote is
    nm_spans: list[tuple[int, int]] = []
    for what, items, out in (("edit", edits, spans), ("not_modeled", not_modeled, nm_spans)):
        for i, item in enumerate(items):
            quote = fg.collapse(item["quote"])
            at = full.find(quote) if quote else -1
            if at < 0:
                problems.append(f"{what} {i + 1}: quote is not verbatim in the text: {item['quote'][:80]!r}"
                                if quote else f"{what} {i + 1}: has no quote")
                if what == "edit":
                    out.append((0, 0))
            else:
                out.append((at, at + len(quote)))

    used = {f for e in edits for f in _stated_figures(e)}
    if any(e["op"] == "extend_act163" for e in edits):
        used.add(("percent", 40.0))

    res.first_year, note = first_year_of(data["first_year"], first_year_override, live)
    said = data["first_year"]
    if said is not None and said not in fg.years_supported(live):
        problems.append(f"first_year {said} is not supported by any date in the text")

    for i, e in enumerate(edits):
        where = f"edit {i + 1} ({e['op']})"
        for kind, value in _stated_figures(e):
            if not fg.has(found, kind, value):
                shown = money(value) if kind == "dollar" else f"{value:g}%"
                problems.append(f"{where}: figure {shown} is not in the text left in force")
        if _wrong_way(e, fg.collapse(fg.mask_repealed(e["quote"]))):
            problems.append(f"{where}: {_points(e['points'])} {'up' if e['points'] > 0 else 'down'} goes against "
                            "the direction its quote gives")
        if e["op"] == "add_points" and e["to"] == "top_n":
            word = fg._UNITS[e["n"]]
            if not re.search(rf"\b({e['n']}|{word})\b", live, re.IGNORECASE):
                problems.append(f"{where}: the number of brackets ({e['n']}) is not in the text")
        if e["op"] == "extend_act163":
            for credit in e["credits"]:
                if "Act 163" not in live and _SECTIONS[credit] not in live:
                    problems.append(f"{where}: the text names neither Act 163 nor section {_SECTIONS[credit]}")
        try:
            own = _current_values(e)
        except EditError as err:
            problems.append(f"{where}: {err}")
            continue
        start, end = spans[i]
        for f in found:
            if start <= f.start and f.end <= end and (f.kind, f.value) not in used | own:
                problems.append(f"{where}: its quote states {f.shown.strip()!r}, which no edit uses (with a "
                                "threshold, use income_over or add_points to=over)")
        # a rate with no threshold of its own must not sit in a sentence that names one
        no_threshold = e["op"] in ("set_top_rate", "capital_gains_rate", "eitc_percent") or (
            e["op"] == "add_points" and e["to"] != "over")
        if no_threshold and end > start:
            near = [s for s in fg.sentences(live) if _overlaps(*s, [(start, end)])]
            for f in found:
                if (f.kind == "dollar" and _overlaps(f.start, f.end, near) and (f.kind, f.value) not in used | own
                        and not _overlaps(f.start, f.end, nm_spans)):
                    problems.append(f"{where}: the same sentence names {f.shown.strip()}, which this edit ignores")

    problems.extend(_changed_twice(edits))

    for e in edits:
        try:
            _, _, notes = _thresholds(e)
        except EditError as err:
            problems.append(str(err))
            continue
        res.assumed.extend(n for n in notes if n not in res.assumed)
    if edits:
        if note:
            res.assumed.insert(0, note)
        if any(e["op"] == "extend_act163" for e in edits):
            res.assumed.append("Act 163's own figures are used (they are not restated in the text).")
        try:
            res.spec = build(edits, res.first_year, name)
            # every blank must be fillable: apply each with a value too
            probe = probe_values(edits)
            if probe:
                build(edits, res.first_year, name, probe)
        except (EditError, ConfigError) as e:
            res.spec = None
            problems.append(f"the edits cannot be applied: {e}")

    for f in found:
        if (f.kind, f.value) not in used and not _overlaps(f.start, f.end, nm_spans):
            w = f.shown.strip()
            if w not in res.warnings:
                res.warnings.append(w)
    if edits and not any(e["op"] == "extend_act163" for e in edits):
        res.end_words = list(dict.fromkeys(m[0] for m in _ENDS.finditer(live)
                                           if not _overlaps(m.start(), m.end(), nm_spans)))
    res.problems = list(dict.fromkeys(problems))
    if res.problems:
        res.spec = None
    return res


def probe_values(edits: list[dict]) -> dict[int, float]:
    """A stand-in figure for each blank, high enough not to cut any rate: used to check and compare readings."""
    return {i: 99.5 if edits[i]["op"] == "eitc_percent" else 19.5 for i in blank_indexes(edits)}


# --------------------------------------------------------------------------- translate


@dataclass
class EditTranslation:
    result: EditCheck
    responses: list[str]
    attempts: int


def translate_edits(text: str, name: str, runner: Callable[[str], str] = run_claude,
                    first_year: int | None = None) -> EditTranslation:
    """Prompt, run, parse, check; one retry with the problems appended."""
    prompt = build_prompt(text)
    responses: list[str] = []
    result = EditCheck()
    for attempt in (1, 2):
        raw = runner(prompt if attempt == 1 else retry_prompt(prompt, responses[-1], result.problems))
        responses.append(raw)
        try:
            result = check(parse_edits(raw), text, name, first_year)
        except TranslationError as e:
            result = EditCheck(problems=[f"response could not be parsed: {e}"])
        if result.verdict != "invalid":
            break
    return EditTranslation(result, responses, len(responses))


# --------------------------------------------------------------------------- blanks


def blank_lever(edits: list[dict], index: int, first_year: int, name: str) -> Lever:
    """The solver lever for the blank in ``edits[index]``: each setting re-applies the whole edit list."""
    e = edits[index]
    op = e["op"]
    base = build(edits, first_year, name)          # every other edit, the blank left out

    def apply(spec, value: float) -> dict:
        return build(edits, first_year, name, {index: float(value)})

    if op in ("capital_gains_rate", "set_top_rate", "eitc_percent"):
        lever = LEVERS["top_rate" if op == "set_top_rate" else op]
        lo, hi = lever.bounds(base)
        if op == "eitc_percent":
            from tax_modeler.simulator.credits import current_law_eitc_percent
            # current law's percent falls after TY2027: search from its lowest, not from TY2027's
            lo = min(current_law_eitc_percent(y) for y in range(first_year, FIRST_YEAR_RANGE[1] + 1))
        return Lever(lever.name, lever.label, lever.unit, lever.step, apply, lambda s: (lo, hi))

    before = vintages(build(edits[:index], first_year, name))
    floors, up_to, _ = _thresholds(e)
    if op == "income_over":
        lo = max(max(rates_between(rows, floors[fs], up_to[fs] if up_to else None))
                 for v in before for fs, rows in v["brackets"].items())
        return Lever("blank_rate", blank_name(e), "%", 0.05, apply, lambda s: (lo, max(lo, TOP_RATE_LIMIT)))
    top = 0.0
    for v in before:
        for fs, rows in v["brackets"].items():
            split, hit = _targets(e, rows, floors, fs)
            top = max(top, max(split[i][1] for i in hit))
    return Lever("blank_points", blank_name(e), "points", 0.05, apply,
                 lambda s: (0.0, max(0.0, TOP_RATE_LIMIT - top)))
