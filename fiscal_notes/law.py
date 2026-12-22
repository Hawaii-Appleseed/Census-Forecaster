"""Current law for the prompt, the confirm screen and the note, from the ``tax_law`` records with their citations."""
from __future__ import annotations

import re
from collections.abc import Iterable

from tax_law import load, overlay, words

_BILL_SECTION = re.compile(r"(?m)^SECTION (\d+)\.")
EITC, FOOD = "credits.eitc.percent", "credits.food_excise.table"
GAINS, EXEMPTION = "income_tax.capital_gains.alternative_rate", "income_tax.personal_exemption"
DEDUCTION, BRACKETS = "income_tax.standard_deduction", "income_tax.brackets"


# --- figures ------------------------------------------------------------------------------------


def act163_last_year() -> int:
    """The last tax year of Act 163's credits."""
    return load().at(2027).record(EITC).last_year


def values(rid: str) -> list:
    """The provision's values over the modeled years, each once, in order."""
    out: list = []
    for c in overlay.standing([rid]):
        if c.current.value not in out:
            out.append(c.current.value)
    return out


def cite(*ids: str) -> str:
    """Each citation once, for every record in force over the modeled years."""
    return "; ".join(dict.fromkeys(words.cite(c.current) for rid in ids for c in overlay.standing([rid])))


def prompt_figures() -> dict[str, str]:
    """What ``prompt.md``'s ``{{...}}`` stand for."""
    last = act163_last_year()
    return {"eitc_act163": f"{load().at(last)[EITC]:g}", "eitc_after": f"{load().at(last + 1)[EITC]:g}",
            "act163_last_year": str(last), "gains_limit": f"{load().at(last)[GAINS]:g}"}


# --- a bill over the law ------------------------------------------------------------------------


def _set_by(spec: dict | None) -> set[str]:
    """Provisions the plan sets, whether or not that changes the law."""
    return {rid for block in ("income_tax", "credits") for k, v in ((spec or {}).get(block) or {}).items()
            if v != "current_law" and (rid := overlay.provision_of(f"{block}.{k}"))}


def unscored(provisions: list[dict], text: str, spec: dict | None) -> list[str]:
    """Provisions on record that the bill amends in a way the plan leaves out."""
    parts = _BILL_SECTION.split(text)
    sections = {int(n): body for n, body in zip(parts[1::2], parts[2::2], strict=True)}
    ids: set[str] = set()
    for p in provisions:
        if p.get("modeled") and not p.get("blank"):
            continue
        ids |= overlay.touched(sections.get(p.get("section"), p["quote"]))
    return [rid for rid in words.LABELS if rid in ids - _set_by(spec)]


def changes(spec: dict, provisions: Iterable[dict] = ()) -> list[tuple[str, list[str]]]:
    """(provision with its status, its lines) for everything the plan changes."""
    rough = {overlay.provision_of(k) for p in provisions if p.get("approximate") for k in p["spec_keys"]}
    return [(f"{words.LABELS[rid]} ({'scored approximately' if rid in rough else 'scored'}; current law: "
             f"{'; '.join(dict.fromkeys(words.cite(r) for r in records))})", lines)
            for rid, records, lines in overlay.described(overlay.lay(spec))]


def standing(ids: list[str]) -> list[str]:
    """One line per provision and run of years: the law as it is."""
    return [f"{words.LABELS[c.id]}, {words.years(c.first_year, c.last_year)}: {words.value(c.id, c.current.value)} "
            f"({words.cite(c.current)})" for c in overlay.standing(ids)]
