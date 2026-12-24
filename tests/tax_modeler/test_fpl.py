"""Hawaiʻi's poverty guidelines (tax_modeler.benefits._fpl) against HHS's notices."""
from __future__ import annotations

import pytest
from tax_modeler.benefits._fpl import EARLIEST_FPL_YEAR, fpl_basis, fpl_year_for, hawaii_fpl
from tax_modeler.errors import ConfigError

# The Hawaiʻi table in each Federal Register notice, sizes 1 to 8 and each additional person, as printed.
NOTICES = {
    2023: ([16_770, 22_680, 28_590, 34_500, 40_410, 46_320, 52_230, 58_140], 5_910),  # 88 FR 3424
    2024: ([17_310, 23_500, 29_690, 35_880, 42_070, 48_260, 54_450, 60_640], 6_190),  # 89 FR 2961
    2025: ([17_990, 24_320, 30_650, 36_980, 43_310, 49_640, 55_970, 62_300], 6_330),  # 90 FR 5917
    2026: ([18_360, 24_890, 31_420, 37_950, 44_480, 51_010, 57_540, 64_070], 6_530),  # 91 FR 1797
}


@pytest.mark.parametrize("year", NOTICES)
def test_published_years_match_the_notice(year):
    table, extra = NOTICES[year]
    assert [hawaii_fpl(year, household_size=n) for n in range(1, 9)] == table
    assert hawaii_fpl(year, household_size=10) == table[-1] + 2 * extra
    assert fpl_basis(year) == f"the {year} guideline"


def test_projected_years_raise_the_last_notice():
    last = hawaii_fpl(2026, household_size=4)
    assert hawaii_fpl(2027, household_size=4) == pytest.approx(last * 1.035)
    assert hawaii_fpl(2028, household_size=4) == pytest.approx(last * 1.035 * 1.025)
    assert fpl_basis(2027) == "the 2026 guideline raised 3.5 percent"


@pytest.mark.parametrize("call", [
    lambda: hawaii_fpl(2030, household_size=2), lambda: hawaii_fpl(2022, household_size=2),
    lambda: hawaii_fpl(2025, household_size=0), lambda: fpl_basis(2030)])
def test_unsupported_input_raises(call):
    with pytest.raises(ConfigError):
        call()


def test_a_run_uses_its_own_year_or_the_earliest_table():
    """School meals carry rates from 2022, before the first table: those runs use the earliest one."""
    assert EARLIEST_FPL_YEAR == 2023
    assert [fpl_year_for(y) for y in (2022, 2023, 2024, 2025, 2028)] == [2023, 2023, 2024, 2025, 2028]
