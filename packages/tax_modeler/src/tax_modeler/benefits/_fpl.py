"""Hawaiʻi's federal poverty guidelines, by year and household size.

HHS publishes the guidelines each January, with a table of its own for Hawaiʻi. Every income limit set as a
percentage of poverty is tested against them: Medicaid, WIC, LIHEAP, child care, housing, the health premium
credit, school meals and the hypothetical RxKids program. (SNAP's limits come from USDA's own tables, in
``benefits/snap.py``.)

Key each table by the year in its notice's title. Until December 2026 this module filed HHS's 2023 table under
2024 and had no real 2025 table, so every limit was 3 to 5 percent low.

Each January: add the new notice to ``_PUBLISHED``, drop that year from ``_PROJECTED`` and redo the years after it.
"""
from __future__ import annotations

from tax_modeler.errors import ConfigError

#: Published guidelines, in annual dollars: year -> (one person, each additional person). HHS spaces the
#: household sizes evenly, so the two numbers give the whole table.
_PUBLISHED: dict[int, tuple[int, int]] = {
    2023: (16_770, 5_910),  # 88 FR 3424
    2024: (17_310, 6_190),  # 89 FR 2961
    2025: (17_990, 6_330),  # 90 FR 5917
    2026: (18_360, 6_530),  # 91 FR 1797
}

#: Years HHS has not published yet, as multiples of the last published table. A year's guideline rises with the
#: calendar-year average of the CPI-U in the year before it (42 U.S.C. 9902(2)).
#: 2027: the CPI-U averaged 3.5 percent more in 2026 than in 2025 (BLS, through November; December held level).
#: 2028: 2.5 percent more in 2027 than in 2026, from the 2.4 percent rise over 2027 in the Philadelphia Fed's
#: Survey of Professional Forecasters, November 2026.
_PROJECTED: dict[int, float] = {
    2027: 1.035,
    2028: 1.035 * 1.025,
}

_SUPPORTED_FPL_YEARS = (*_PUBLISHED, *_PROJECTED)

#: Earliest year with a guideline.
EARLIEST_FPL_YEAR = min(_SUPPORTED_FPL_YEARS)


def hawaii_fpl(year: int = 2024, *, household_size: int = 1) -> float:
    """Hawaiʻi's annual poverty guideline in ``year`` for a household of ``household_size``.

    Published years return HHS's table; later ones raise the last table by ``_PROJECTED``. Any other year
    raises ``ConfigError``.
    """
    if household_size <= 0:
        raise ConfigError("household_size must be >= 1")
    if year in _PUBLISHED:
        base, factor = _PUBLISHED[year], 1.0
    elif year in _PROJECTED:
        base, factor = _PUBLISHED[max(_PUBLISHED)], _PROJECTED[year]
    else:
        raise ConfigError(f"hawaii_fpl: year {year} not supported", available=list(_SUPPORTED_FPL_YEARS))
    first, step = base
    return float(first + step * (household_size - 1)) * factor


def fpl_basis(year: int) -> str:
    """Where ``year``'s guideline comes from, in words, for a page or a note that quotes it."""
    if year in _PUBLISHED:
        return f"the {year} guideline"
    if year in _PROJECTED:
        return f"the {max(_PUBLISHED)} guideline raised {(_PROJECTED[year] - 1) * 100:.1f} percent"
    raise ConfigError(f"fpl_basis: year {year} not supported", available=list(_SUPPORTED_FPL_YEARS))


def fpl_year_for(tax_year: int) -> int:
    """The guideline year a run's income tests use: its tax year, or the earliest table for a run before it.

    Benefit modules pass the run's ``tax_year``, so a projected run (TY2028, say) is tested against that year's
    limits. School meals carry rates from 2022, before the first table here; those runs use the earliest one.
    Years past the last projection pass through and raise in :func:`hawaii_fpl`.
    """
    return max(int(tax_year), EARLIEST_FPL_YEAR)


__all__ = ["hawaii_fpl", "fpl_basis", "fpl_year_for", "EARLIEST_FPL_YEAR"]
