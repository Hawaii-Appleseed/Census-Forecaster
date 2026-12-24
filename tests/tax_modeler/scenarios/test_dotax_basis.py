"""tax_modeler.scenarios.dotax_basis: DOTAX's Act 24 lines and its credit method."""
import json

import pandas as pd
import pytest
from tax_modeler.scenarios.dotax_basis import (
    ESTIMATE,
    compare,
    credits_on_dotax_basis,
    dotax_estimate,
)


def test_lines_add_to_the_five_year_total_in_the_source_file():
    source = json.loads(ESTIMATE.with_name("dotax_act24_source.json").read_text(encoding="utf-8"))
    assert dotax_estimate().sum().sum() == pytest.approx(source["five_year_total_M"], abs=0.05)
    if source["date"] == "September 3, 2026":    # that day's presentation, slide 22
        credits = dotax_estimate().drop(index="brackets").sum()
        assert credits.to_list() == pytest.approx([58.4, 132.0, 134.1, 181.0, 188.1], abs=0.15)


def test_claim_growth_reproduces_dotax_credit_lines():
    est = dotax_estimate()
    for year in range(2027, 2032):
        own = credits_on_dotax_basis(year)
        for line, value in own.items():
            # The first year is May's $76.8M; September cut it to $58.4M without a published reason.
            want = 76.8 if (line, year) == ("renewable_energy", 2027) else est.loc[line, year]
            assert value == pytest.approx(want, abs=0.25), (line, year)


def test_compare_adds_up():
    enh = pd.DataFrame([{"scenario": "MID", "tax_year": y, "bracket_delta_static_$M": 70.0, "eti_response_$M": -15.0,
                         "pte_shift_$M": 0.0, "nonresident_static_$M": 14.0, "nonresident_response_$M": -1.0,
                         "reec_savings_$M": 50.0, "cgec_savings_$M": 30.0, "tcra_savings_$M": 0.0,
                         "htbitc_savings_$M": 1.0} for y in range(2027, 2032)])
    t = compare(enh).set_index("line")
    assert t.loc["Total", "mid_$M"] == pytest.approx(5 * (70 - 15 + 14 - 1 + 50 + 30 + 1))
    assert t.loc["Brackets, static", "dotax_basis_$M"] == pytest.approx(5 * 84)
    assert t.loc["Total", "dotax_$M"] == pytest.approx(dotax_estimate().sum().sum(), abs=0.5)
