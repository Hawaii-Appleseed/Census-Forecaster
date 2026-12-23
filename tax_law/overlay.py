"""A bill laid over the law: each provision a plan changes, current and proposed, by tax year.

The plan is an ``IncomeTaxSpec`` dict, the form ``fiscal_notes`` translates bills into, so there is one format for a
bill's changes. Laying it over an earlier session's law (``as_of``) shows what an enacted bill did.
"""
from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from typing import Any

from tax_law.corpus import LATEST_SESSION, Law, LawError, Record, load
from tax_law.words import LABELS, differences
from tax_law.words import years as year_words

#: Plan key -> the provision it sets.
SPEC_IDS = {
    "income_tax.brackets": "income_tax.brackets",
    "income_tax.bracket_vintages": "income_tax.brackets",
    "income_tax.standard_deduction": "income_tax.standard_deduction",
    "income_tax.personal_exemption": "income_tax.personal_exemption",
    "income_tax.capital_gains_rate": "income_tax.capital_gains.alternative_rate",
    "credits.eitc_percent": "credits.eitc.percent",
    "credits.food_excise": "credits.food_excise.table",
}
ORDINARY = "no separate limit (taxed as ordinary income)"
THE_BILL = "this bill"


@dataclasses.dataclass(frozen=True)
class Change:
    """One provision over a run of tax years in which neither side changes."""

    id: str
    first_year: int
    last_year: int
    current: Record | None
    proposed: Record | None


def provision_of(spec_key: str) -> str | None:
    """``credits.eitc_percent`` -> ``credits.eitc.percent``; keys inside a setting count as the setting."""
    return next((rid for key, rid in SPEC_IDS.items() if spec_key == key or spec_key.startswith(key + ".")), None)


def food_excise_table(name: str) -> dict:
    """The two tables a plan can name, by what the law was before and after the 2023 session."""
    as_of = {"act163": 2023, "pre_act163": 2022}[name]
    return load().at(2023, as_of=as_of)["credits.food_excise.table"]


def _values(spec: Any, year: int) -> dict[str, Any]:
    """{provision: value} the plan sets for ``year``."""
    if year < spec.first_year:
        return {}
    out: dict[str, Any] = {}
    if (b := spec.brackets_for_year(year)) is not None:
        out["income_tax.brackets"] = {s: [[f, r] for f, r in rows] for s, rows in b.items()}
    if spec.standard_deduction is not None:
        out["income_tax.standard_deduction"] = dict(spec.standard_deduction)
    if spec.personal_exemption is not None:
        out["income_tax.personal_exemption"] = spec.personal_exemption
    if spec.capital_gains_rate is not None:
        cg = spec.capital_gains_rate
        out["income_tax.capital_gains.alternative_rate"] = ORDINARY if isinstance(cg, str) else cg
    if spec.eitc_percent is not None:
        out["credits.eitc.percent"] = spec.eitc_percent
    if spec.food_excise is not None:
        out["credits.food_excise.table"] = food_excise_table(spec.food_excise)
    return out


def propose(spec: dict, law: Law) -> Law:
    """The law for ``law.year`` with the plan's settings in place of what they replace."""
    from tax_modeler.reform.income_tax_spec import IncomeTaxSpec

    records = dict(law.records)
    for rid, v in _values(IncomeTaxSpec.from_dict(spec), law.year).items():
        old = law.record(rid)
        records[rid] = dataclasses.replace(old, value=v, act=THE_BILL, first_year=law.year, last_year=None,
                                           evidence=(), table=None, note="")
    return Law(law.year, law.as_of, records)


def _runs(rows: Iterable[tuple[int, str, Record | None, Record | None]]) -> list[Change]:
    """Consecutive years with the same two values, joined; in the order of ``LABELS``."""
    order = list(LABELS)
    out: list[Change] = []
    for year, rid, a, b in sorted(rows, key=lambda r: (order.index(r[1]), r[0])):
        last = out[-1] if out else None
        if (last and last.id == rid and last.last_year == year - 1
                and (last.current and last.current.value) == (a and a.value)
                and (last.proposed and last.proposed.value) == (b and b.value)):
            out[-1] = dataclasses.replace(last, last_year=year)
        else:
            out.append(Change(rid, year, year, a, b))
    return out


def _years(years: Iterable[int] | None) -> list[int]:
    from tax_modeler.reform.income_tax_spec import FIRST_YEAR_RANGE

    return list(years) if years is not None else list(range(FIRST_YEAR_RANGE[0], FIRST_YEAR_RANGE[1] + 1))


def lay(spec: dict, years: Iterable[int] | None = None, as_of: int = LATEST_SESSION) -> list[Change]:
    """What the plan changes in the law as it stood after session ``as_of``. A setting equal to that law is no change."""
    corpus = load()
    rows = []
    for year in _years(years):
        law = corpus.at(year, as_of)
        rows += [(year, rid, a, b) for rid, a, b in corpus.changes(law, propose(spec, law))]
    return _runs(rows)


def described(changes: list[Change]) -> list[tuple[str, list[Record], list[str]]]:
    """For each provision changed: its id, the current records, and lines such as ``TY2028-2031: 20% -> 40%``.

    Runs of years that differ the same way are one line, even when the law steps between them.
    """
    out = []
    for rid in dict.fromkeys(c.id for c in changes):
        runs: list[tuple[int, int, list[tuple[str, str]]]] = []
        records: list[Record] = []
        for c in (c for c in changes if c.id == rid):
            said = differences(rid, c.current and c.current.value, c.proposed and c.proposed.value)
            if c.current and c.current not in records:
                records.append(c.current)
            if runs and runs[-1][1] == c.first_year - 1 and runs[-1][2] == said:
                runs[-1] = (runs[-1][0], c.last_year, said)
            else:
                runs.append((c.first_year, c.last_year, said))
        out.append((rid, records, [f"{year_words(a, b)}{', ' + who if who else ''}: {text}"
                                   for a, b, said in runs for who, text in said]))
    return out


def standing(ids: Iterable[str], years: Iterable[int] | None = None, as_of: int = LATEST_SESSION) -> list[Change]:
    """The law for these provisions, with nothing laid over it (``current`` and ``proposed`` are the same record)."""
    corpus, wanted = load(), set(ids)
    if unknown := wanted - {r.id for r in corpus.records}:
        raise LawError(f"no provision {sorted(unknown)}")
    return _runs((year, rid, r, r) for year in _years(years)
                 for rid, r in corpus.at(year, as_of).records.items() if rid in wanted)


# --- a bill on the other state taxes ----------------------------------------------------------------

GET_RATES, LEASES = "general_excise.rates", "general_excise.rates.real_property_leases"
#: The blocks of a ``fiscal_notes.state_taxes`` plan.
STATE_BLOCKS = ("general_excise", "transient_accommodations", "cigarettes", "fuel", "liquor", "rental_vehicle")


def is_state(spec: dict) -> bool:
    return any(spec.get(b) for b in STATE_BLOCKS)


def _state_values(spec: dict, law: Law) -> dict[str, Any]:
    """{provision: value} a state tax plan sets, over the law of one calendar year."""
    out: dict[str, Any] = {}
    rates = dict((spec.get("general_excise") or {}).get("rates") or {})
    if "other_rentals" in rates:
        out[LEASES] = rates.pop("other_rentals")
    if rates:
        out[GET_RATES] = {**law[GET_RATES], **rates}
    if tat := spec.get("transient_accommodations"):
        rid = "transient_accommodations.rate"
        out[rid] = tat["rate"] if "rate" in tat else round(law[rid] + tat["rate_change_points"], 4)
    if cig := spec.get("cigarettes"):
        out["tobacco.cigarette_tax_cents"] = cig["cents_per_cigarette"]
    fuel = spec.get("fuel") or {}
    if cents := dict(fuel.get("cents_per_gallon") or {}):
        rid = "fuel.tax_cents_per_gallon"
        highway = cents.pop("diesel_highway", law[rid]["diesel_off_highway"] + law[rid]["diesel_highway_additional"])
        new = {**law[rid], **cents}
        # a plan gives highway diesel's whole tax; the statute, what it pays on top of the off-highway rate
        new["diesel_highway_additional"] = highway - new["diesel_off_highway"]
        out[rid] = new
    if "dollars_per_barrel" in fuel:
        out["fuel.environmental_response_dollars_per_barrel"] = fuel["dollars_per_barrel"]
    if liquor := spec.get("liquor"):
        out["liquor.tax_dollars_per_gallon"] = {**law["liquor.tax_dollars_per_gallon"], **liquor["dollars_per_gallon"]}
    if rental := spec.get("rental_vehicle"):
        out["rental_vehicle.surcharge_dollars_per_day"] = rental["dollars_per_day"]
    return out


def lay_state(spec: dict, years: Iterable[int], as_of: int = LATEST_SESSION) -> list[Change]:
    """As :func:`lay`, for a plan on the other state taxes, by calendar year from its ``effective`` date.

    Exemptions a plan adds or ends are not records, so they are not here: see :func:`state_exemptions`.
    """
    if not spec.get("effective"):
        raise LawError("the plan gives no effective date")
    corpus, start = load(), int(spec["effective"][:4])
    rows = []
    for year in years:
        law = corpus.at(year, as_of)
        if year >= start:
            rows += [(year, rid, law.record(rid), dataclasses.replace(law.record(rid), value=v, act=THE_BILL, first_year=year,
                                                                      last_year=None, evidence=(), table=None, steps=None, note=""))
                     for rid, v in _state_values(spec, law).items() if v != law[rid]]
    return _runs(rows)


def state_exemptions(spec: dict) -> list[tuple[str, str]]:
    """``(what, what the plan does to it)`` for the exemptions a state tax plan adds or ends."""
    ge = spec.get("general_excise") or {}
    ends = []
    if codes := ge.get("repeal_exemptions"):
        from state_revenue import general_excise

        ends = [(general_excise.load_exemptions()[1].get(c, {}).get("name", f"code {c}"), "exempt -> taxed at the general excise rates") for c in codes]
    return [(cat.replace("_", " "), "taxed -> exempt") for cat in ge.get("exempt", [])] + ends


# --- which provisions a bill's words touch ------------------------------------------------------

# chapters each kind of bill is read for
INCOME_TAX, STATE_TAXES = ("235", "209E"), ("237", "237D", "238", "243", "244D", "245", "251")


def _sections(chapters: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(rf"\b((?:{'|'.join(chapters)})-\d+(?:\.\d+)?)((?:\([a-z]\))?)")


_SUBSECTIONS = re.compile(r"\bsubsections?\s+(\([a-z]\)(?:(?:,\s*|\s+)(?:and\s+)?\([a-z]\))*)")
_LETTER = re.compile(r"\(([a-z])\)")


def _covers(section: str) -> list[tuple[str, set[str]]]:
    """``235-51(a)-(c)`` -> ``[("235-51", {"a", "b", "c"})]``; no letters means the whole section."""
    out = []
    for part in section.split(", "):
        base = part.split("(")[0]
        rest = part[len(base):]
        if m := re.fullmatch(r"\(([a-z])\)-\(([a-z])\)", rest):
            out.append((base, {chr(c) for c in range(ord(m[1]), ord(m[2]) + 1)}))
        else:
            out.append((base, set(rest[1]) if rest else set()))
    return out


def touched(text: str, chapters: tuple[str, ...] = INCOME_TAX) -> set[str]:
    """Provisions in the sections of these chapters that a passage says it amends or keeps.

    Only the words before the first quotation mark count when they name a section: that is the amending instruction, and
    the statute it quotes refers to other sections it does not amend. An act that amends an act names them inside.
    """
    lead = text.split('"', 1)[0]
    pattern = _sections(chapters)
    where = lead if pattern.search(lead) else text
    listed = {x for m in _SUBSECTIONS.finditer(lead) for x in _LETTER.findall(m[1])}
    named: dict[str, set[str]] = {}
    for base, letter in pattern.findall(where):
        named.setdefault(base, set()).update(_LETTER.findall(letter))
    if len(named) == 1:
        next(iter(named.values())).update(listed)
    return {r.id for r in load().records for base, letters in _covers(r.section)
            if base in named and (not letters or not named[base] or letters & named[base])}
