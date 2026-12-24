"""Act 24 on the Department of Taxation's basis: how much of the difference is method, and how much is data.

DOTAX's estimate and this model's differ in two ways. Some of it is assumption: DOTAX shows no behavioral response, and
its credit savings are TY2023 claims grown at one rate, with no fall in solar after the federal credit ended and no
unused credit carried forward. The rest is the income each has above the new brackets. :func:`compare` scores this
model's population DOTAX's way, so that what is left over is the second kind.

``data/raw/dotax_act24_estimate.csv`` holds DOTAX's lines by tax year ($M; its fiscal year n+1 is tax year n):

* brackets: the September 3, 2026 Council on Revenues presentation, slide 18
  (https://files.hawaii.gov/tax/useful/cor/2026-09-03-COR-GF-Presentation-DOTAX.pdf);
* credits one by one: the May 26, 2026 Tax Review Commission presentation, page 15
  (https://files.hawaii.gov/tax/stats/trc/docs2025/2026-05-Karacaovali_Presentation_TRC_Legislative_Update.pdf), with
  renewable energy's first year as September's total has it ($58.4M; May had $76.8M);
* other_credits: what is left of September's credit total (renewable fuels, technology infrastructure), which this
  model does not score.

This CSV is the only place the estimate is entered: the Act 24 page and, through Numbers-Registry, the website read it.
``scripts/cor_watch.py`` updates it, with ``dotax_act24_source.json``, when a new Council letter changes the total
(``scripts/update_act24_state_estimate.py``). By hand: change both files together, then run ``scripts/render_results.py``
and ``scripts/build_site.py``.

``DOTAX_CLAIM_GROWTH`` is inferred: DOTAX has not published its method, but this rate reproduces its May renewable
energy and capital goods lines to about $0.2M a year.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tax_modeler.scenarios import sb3125_cd1_credits as credits

ESTIMATE = Path(__file__).resolve().parent.parent / "data" / "raw" / "dotax_act24_estimate.csv"
DOTAX_CLAIM_GROWTH = 0.0392
#: DOTAX's September slides put the research and high technology repeals at TY2028; the act says January 1, 2029.
DOTAX_REPEAL_YEAR = 2028

_CREDITS = {   # line -> (label, the chain's column)
    "renewable_energy": ("Renewable energy credit", "reec_savings_$M"),
    "capital_goods": ("Capital goods credit", "cgec_savings_$M"),
    "research": ("Research credit", "tcra_savings_$M"),
    "high_technology": ("High technology credit", "htbitc_savings_$M"),
}


def dotax_estimate() -> pd.DataFrame:
    """DOTAX's published estimate, line by tax year ($M)."""
    d = pd.read_csv(ESTIMATE, index_col="line")
    d.columns = d.columns.astype(int)
    return d


def credits_on_dotax_basis(year: int) -> dict[str, float]:
    """Savings by credit ($M): TY2023 claims grown at DOTAX's rate, less what the act still allows."""
    g = (1.0 + DOTAX_CLAIM_GROWTH) ** (year - credits.BASE_YEAR)
    reec = (credits.REEC_INDIVIDUAL_TOTAL_M + credits.REEC_CORPORATE_TOTAL_M + credits.REEC_OTHER_TOTAL_M) * g
    allowed = credits.REEC_CAP_2027_2030_M if year <= credits.REEC_SUNSET_LAST_VINTAGE else 0.0
    return {
        "renewable_energy": reec - allowed,
        "capital_goods": credits.CGEC_TOTAL_M * g if year > credits.CGEC_SUNSET_YEAR else 0.0,
        "research": min(credits.TCRA_TOTAL_M * g, credits.TCRA_CAP_M) if year == DOTAX_REPEAL_YEAR else 0.0,
        "high_technology": credits.HTBITC_TOTAL_M * g if year >= DOTAX_REPEAL_YEAR else 0.0,
    }


def compare(enhanced: pd.DataFrame, scenario: str = "MID") -> pd.DataFrame:
    """The scenario's total over its years beside DOTAX's: ``line``, ``dotax_$M``, ``dotax_basis_$M``, ``mid_$M``.

    ``enhanced`` is the chain's enhanced.csv. Nonresidents are in the brackets of all three."""
    rows = enhanced[enhanced["scenario"] == scenario]
    years = [int(y) for y in rows["tax_year"]]
    est = dotax_estimate()[years].sum(axis=1)
    own = [credits_on_dotax_basis(y) for y in years]
    static = float((rows["bracket_delta_static_$M"] + rows["nonresident_static_$M"]).sum())
    response = float((rows["eti_response_$M"] + rows["pte_shift_$M"] + rows["nonresident_response_$M"]).sum())
    out = [("Brackets, static", est["brackets"], static, static),
           ("Behavioral response", 0.0, 0.0, response)]
    out += [(label, est[k], sum(o[k] for o in own), float(rows[col].sum())) for k, (label, col) in _CREDITS.items()]
    out.append(("Other credits", est["other_credits"], 0.0, 0.0))
    t = pd.DataFrame(out, columns=["line", "dotax_$M", "dotax_basis_$M", "mid_$M"])
    t.loc[len(t)] = ["Total", *t[["dotax_$M", "dotax_basis_$M", "mid_$M"]].sum()]
    return t
