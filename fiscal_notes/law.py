"""Current law for the prompt, the confirm screen and the note, from the ``tax_law`` records with their citations."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Iterable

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


def unscored(provisions: list[dict], text: str, spec: dict | None,
             chapters: tuple[str, ...] = overlay.INCOME_TAX) -> list[str]:
    """Provisions on record that the bill amends in a way the plan leaves out."""
    parts = _BILL_SECTION.split(text)
    sections = {int(n): body for n, body in zip(parts[1::2], parts[2::2], strict=True)}
    ids: set[str] = set()
    for p in provisions:
        if p.get("modeled") and not p.get("blank"):
            continue
        ids |= overlay.touched(sections.get(p.get("section"), p["quote"]), chapters)
    return [rid for rid in words.LABELS if rid in ids - _set_by(spec) - _state_set_by(spec)]


def changes(spec: dict, provisions: Iterable[dict] = ()) -> list[tuple[str, list[str]]]:
    """(provision with its status, its lines) for everything the plan changes."""
    rough = {overlay.provision_of(k) for p in provisions if p.get("approximate") for k in p["spec_keys"]}
    return [(f"{words.LABELS[rid]} ({'scored approximately' if rid in rough else 'scored'}; current law: "
             f"{'; '.join(dict.fromkeys(words.cite(r) for r in records))})", lines)
            for rid, records, lines in overlay.described(overlay.lay(spec))]


def standing(ids: list[str]) -> list[str]:
    """One line per provision and run of years: the law as it is."""
    def when(c: overlay.Change) -> str:
        years = words.years(c.first_year, c.last_year)
        return years if c.id.startswith(("income_tax.", "credits.", "conformity.")) else years.removeprefix("TY")

    return [f"{words.LABELS[c.id]}, {when(c)}: {words.value(c.id, c.current.value)} "
            f"({words.cite(c.current)})" for c in overlay.standing(ids)]


# --- a bill on the general excise, hotel or excise taxes -----------------------------------------

GET_RATES, LEASES = "general_excise.rates", "general_excise.rates.real_property_leases"
SURCHARGE, HOTEL = "general_excise.county_surcharge.highest_rate", "transient_accommodations.rate"
NOT_ON_RECORD = "current rate from the tax department's reports, not checked against the statute"


def _state_set_by(spec: dict | None) -> set[str]:
    spec = spec or {}
    rates = (spec.get("general_excise") or {}).get("rates") or {}
    return ({HOTEL} if spec.get("transient_accommodations") else set()) | (
        {LEASES} if "other_rentals" in rates else set()) | ({GET_RATES} if set(rates) - {"other_rentals"} else set())


def _periods(start: dt.date, last_fy: int, said: Callable[[int], str]) -> list[str]:
    """``said(calendar year)`` from ``start`` to the end of ``last_fy``, a line per run of years that say the same.
    The last run is open: nothing on record ends it within the years scored."""
    runs: list[tuple[str, int, str]] = []
    for year in range(start.year, last_fy + 1):
        text = said(year)
        if runs and runs[-1][2] == text:
            runs[-1] = (runs[-1][0], year, text)
        else:
            runs.append((f"{start:%B %Y}" if year == start.year else f"January {year}", year, text))
    return [f"{first} to December {last}: {text}" if (first, last, text) != runs[-1] else f"from {first}: {text}"
            for first, last, text in runs]


def _change(now: float, new: float, fmt: Callable[[float], str]) -> str:
    return f"{fmt(now)} (no change)" if abs(now - new) < 1e-9 else f"{fmt(now)} -> {fmt(new)}"


def _percent(v: float) -> str:
    return f"{round(v, 4):g}%"


def _cents(v: float) -> str:
    return f"{round(v, 1):g} cents"


def _dollars(v: float) -> str:
    return f"${v:,.2f}"


def state_changes(spec: dict, start: dt.date, last_fy: int, provisions: Iterable[dict] = ()) -> list[tuple[str, list[str]]]:
    """As :func:`changes`, for a ``state_taxes`` spec, by date from ``start`` to the end of fiscal year ``last_fy``.

    The general excise and hotel taxes come from the records. The other taxes have none yet: their current rate is the
    one the scorer uses, and the line says so.
    """
    from state_revenue import excise, general_excise

    corpus = load()
    rough = {k for p in provisions if p.get("approximate") for k in p["spec_keys"]}
    out: list[tuple[str, list[str]]] = []

    def add(key: str, label: str, source: str, lines: list[str]) -> None:
        how = "scored approximately" if any(k == key or k.startswith(key + ".") or key.startswith(k + ".")
                                            for k in rough) else "scored"
        out.append((f"{label} ({how}; {source})", lines))

    def on_record(rid: str) -> str:
        cites = [words.cite(corpus.at(y).record(rid)) for y in range(start.year, last_fy + 1) if rid in corpus.at(y)]
        return "current law: " + "; ".join(dict.fromkeys(cites))

    ge = spec.get("general_excise") or {}
    for cat in ge.get("exempt", []):
        activity = "services" if cat == "medical_services" else "retailing"

        def exempted(year: int, activity: str = activity) -> str:
            law = corpus.at(year)
            county = f", and up to {_percent(law[SURCHARGE])} county surcharge" if SURCHARGE in law else ""
            return f"{_percent(law[GET_RATES][activity])}{county} -> exempt"

        add("general_excise.exempt", f"General excise tax on {cat.replace('_', ' ')}", on_record(GET_RATES),
            _periods(start, last_fy, exempted))
    for rid, keys in ((GET_RATES, [k for k in ge.get("rates", {}) if k != "other_rentals"]),
                      (LEASES, [k for k in ge.get("rates", {}) if k == "other_rentals"])):
        lines: dict[str, list[str]] = {}
        for k in keys:
            def rated(year: int, k: str = k, rid: str = rid) -> str:
                law = corpus.at(year)[rid]
                return _change(law[k] if isinstance(law, dict) else law, ge["rates"][k], _percent)

            for line in _periods(start, last_fy, rated):
                lines.setdefault(line, []).append(words.ACTIVITIES[k])
        if keys:
            add("general_excise.rates", words.LABELS[rid], on_record(rid),
                [f"{', '.join(who)}, {line}" for line, who in lines.items()])
    for code in ge.get("repeal_exemptions", []):
        name = general_excise.load_exemptions()[1].get(code, {}).get("name", f"code {code}")
        add("general_excise.repeal_exemptions", f"General excise exemption: {name}",
            "from the tax department's list of exemptions, not checked against the statute",
            _periods(start, last_fy, lambda year: "exempt -> taxed at the general excise rates"))
    if tat := spec.get("transient_accommodations"):
        def hotel(year: int) -> str:
            now = corpus.at(year)[HOTEL]
            return _change(now, tat["rate"] if "rate" in tat else now + tat["rate_change_points"], _percent)

        add("transient_accommodations", words.LABELS[HOTEL], on_record(HOTEL), _periods(start, last_fy, hotel))

    def off_record(key: str, label: str, now: float, new: float, fmt: Callable[[float], str]) -> None:
        add(key, label, NOT_ON_RECORD, _periods(start, last_fy, lambda year: _change(now, new, fmt)))

    if cig := spec.get("cigarettes"):
        off_record("cigarettes", "Tax per cigarette", 100 * excise.rate_on("cigarettes", start),
                   cig["cents_per_cigarette"], _cents)
    fuel = spec.get("fuel") or {}
    for kind, cents in (fuel.get("cents_per_gallon") or {}).items():
        off_record(f"fuel.cents_per_gallon.{kind}", f"State fuel tax per gallon, {kind.replace('_', ' ')}",
                   100 * excise.fuel_rates()[kind], cents, _cents)
    if "dollars_per_barrel" in fuel:
        off_record("fuel.dollars_per_barrel", "Environmental response tax per barrel", excise.fuel_rates()["ert_barrel"],
                   fuel["dollars_per_barrel"], _dollars)
    for kind, dollars in ((spec.get("liquor") or {}).get("dollars_per_gallon") or {}).items():
        off_record(f"liquor.dollars_per_gallon.{kind}", f"Liquor tax per gallon, {kind}", excise.LIQUOR_RATES[kind],
                   dollars, _dollars)
    if rental := spec.get("rental_vehicle"):
        off_record("rental_vehicle", "Rental vehicle surcharge per day", excise.rate_on("rental_vehicle", start),
                   rental["dollars_per_day"], _dollars)
    return out
