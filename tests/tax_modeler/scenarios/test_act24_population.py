"""``act24_population.build_units``: the synthetic $1M+ tail is calibrated to
DOTAX's TY2023 $1M+ tax until re-scoring lands on it, then aged to the PUMS
income dollar year with the scenario's top-income premium (audit of September
29, 2026; see test_top_income_synthesis.py)."""
from __future__ import annotations

import numpy as np
import pytest
import tax_modeler.calibration.cg_anchor as cg_anchor
import tax_modeler.calibration.cg_imputation as cg_imputation
from tax_modeler.calibration.cg_anchor import tail_gains_M
from tax_modeler.scenarios import act24_population, top_income_synthesis
from tax_modeler.scenarios.act24_population import build_units
from tax_modeler.scenarios.top_income_synthesis import (
    DOTAX_1M_PLUS_TAX_TARGET_M,
    age_synthetic_tail,
    calibrate_synthetic_tail_to_tax_target,
    hold_tail_gains,
    synthetic_tail_aging_factor,
)

CAL_TAX_YEAR = 2023
INCOME_COLS = ["income", "agi", "synthetic_total_income", "earned_income",
               "investment_income", "primary_wagp", "primary_intp"]


def test_top_premium_is_required(tail_units, ded_params):
    with pytest.raises(TypeError, match="top_premium"):
        build_units(tail_units, alpha=1.5, ded_params=ded_params, cal_tax_year=CAL_TAX_YEAR)


@pytest.fixture
def no_synthesis(monkeypatch):
    """build_units on a frame that already carries its tail: synthesis and the
    capital-gains imputation (which need the calibrated base) pass it through."""
    monkeypatch.setattr(top_income_synthesis, "synthesize_top_filers",
                        lambda df, pareto_alpha, spread: df.copy())
    monkeypatch.setattr(cg_imputation, "impute_capital_gains_from_soi", lambda df: df)


@pytest.mark.parametrize("premium", [0.003, 0.010, 0.023])
def test_tail_calibrated_to_the_dotax_year_then_aged(no_synthesis, tail_units, ded_params, score,
                                             premium):
    units, tail_k = build_units(tail_units, alpha=1.5, top_premium=premium, spread="pareto",
                                ded_params=ded_params, cal_tax_year=CAL_TAX_YEAR)

    held = lambda u: score(hold_tail_gains(u, tail_gains_M()))  # noqa: E731
    calibrated, k = calibrate_synthetic_tail_to_tax_target(held(tail_units), score=held)
    assert tail_k == k
    m = tail_units["is_synthetic_ultra_high"].to_numpy(dtype=bool)
    tax = lambda df: float((df.loc[m, "hi_tax_liability"] * df.loc[m, "weight"]).sum() / 1e6)  # noqa: E731
    assert tax(calibrated) == pytest.approx(DOTAX_1M_PLUS_TAX_TARGET_M, rel=1e-3)

    g = synthetic_tail_aging_factor(premium)
    for col in INCOME_COLS:
        np.testing.assert_allclose(units.loc[m, col], tail_units.loc[m, col] * k * g,
                                   rtol=1e-12, err_msg=col)
        np.testing.assert_array_equal(units.loc[~m, col], tail_units.loc[~m, col], err_msg=col)
    # Re-scored on the calibration basis at the aged incomes.
    aged = score(age_synthetic_tail(calibrated, top_premium=premium))
    np.testing.assert_allclose(units["hi_tax_liability"], aged["hi_tax_liability"])
    assert tax(units) > DOTAX_1M_PLUS_TAX_TARGET_M * g * 0.99


def test_soi_spread_scales_only_income_above_one_million(no_synthesis, tail_units, ded_params, score):
    """The national spread keeps the class's floor: no filer is lifted off $1M,
    and the tail still lands on DOTAX's tax."""
    units, k = build_units(tail_units, alpha=1.5, top_premium=0.01, spread="soi",
                           ded_params=ded_params, cal_tax_year=CAL_TAX_YEAR)
    m = tail_units["is_synthetic_ultra_high"].to_numpy(dtype=bool)
    g = synthetic_tail_aging_factor(0.01)
    base = tail_units.loc[m, "income"].to_numpy()
    want = 1e6 + k * (base - 1e6)
    np.testing.assert_allclose(units.loc[m, "income"], want * g, rtol=1e-12)
    # wages and gains move with the row's income, so its composition holds
    np.testing.assert_allclose(units.loc[m, "primary_intp"] / units.loc[m, "income"],
                               tail_units.loc[m, "primary_intp"] / base, rtol=1e-12)
    held = lambda u: score(hold_tail_gains(u, tail_gains_M()))  # noqa: E731
    cal, k2 = calibrate_synthetic_tail_to_tax_target(held(tail_units), score=held, floor=1e6)
    tax = float((cal.loc[m, "hi_tax_liability"] * cal.loc[m, "weight"]).sum() / 1e6)
    assert k2 == k and tax == pytest.approx(DOTAX_1M_PLUS_TAX_TARGET_M, rel=1e-3)


def test_tail_tax_is_calibrated_with_the_gains_it_is_scored_with(no_synthesis, tail_units, ded_params, score):
    """DOTAX's gains at $1M+ and DOTAX's tax hold together. Calibrated on the model's larger gains, the tail's tax rose
    above the target once ``cg_anchor`` lowered them (the difference became ordinary income)."""
    units, _ = build_units(tail_units, alpha=1.5, top_premium=0.01, ded_params=ded_params, cal_tax_year=CAL_TAX_YEAR)
    m = units["is_synthetic_ultra_high"].to_numpy(dtype=bool)
    g = synthetic_tail_aging_factor(0.01)
    gains = (units["synthetic_cg_share"] * units["income"] * units["weight"])[m].sum() / 1e6 / g
    assert gains == pytest.approx(tail_gains_M(), rel=1e-9)
    # the shares keep their pattern: rising with income
    want = tail_units.loc[m, "synthetic_cg_share"] / tail_units.loc[m, "synthetic_cg_share"].iloc[0]
    got = units.loc[m, "synthetic_cg_share"] / units.loc[m, "synthetic_cg_share"].iloc[0]
    np.testing.assert_allclose(got, want)


def test_gains_that_do_not_fit_in_the_tail_are_refused(tail_units):
    with pytest.raises(ValueError, match="does not fit"):
        hold_tail_gains(tail_units, 1e6)


def test_soi_tier_specs_reproduce_the_national_table():
    """Each SOI tier keeps its share of $1M+ returns and its average AGI, and
    filers start at $1M rather than at one average per tier."""
    from tax_modeler.adjustments.ultra_high_income_synthesizer_v2 import soi_tier_specs
    from tax_modeler.calibration.soi_top_anchor import load_soi_top_anchors

    tiers = load_soi_top_anchors(2022)
    national = sum(t.n_returns_national for t in tiers)
    specs = soi_tier_specs(1_633)
    assert sum(s["filers"] for s in specs) == pytest.approx(1_633)
    for i, t in enumerate(tiers):
        top = tiers[i + 1].agi_lo if i + 1 < len(tiers) else np.inf
        mine = [s for s in specs if t.agi_lo <= s["avg_agi"] < top]
        n = sum(s["filers"] for s in mine)
        assert n == pytest.approx(1_633 * t.n_returns_national / national)
        assert sum(s["filers"] * s["avg_agi"] for s in mine) / n == pytest.approx(t.avg_agi, rel=1e-6)
    assert min(s["avg_agi"] for s in specs) < 1.05e6


def test_mid_gains_factors_builds_with_the_premium(monkeypatch, tail_units):
    seen = {}

    def fake_build_units(base, **kw):
        seen.update(kw)
        return base, 1.0

    monkeypatch.setattr(act24_population, "build_units", fake_build_units)
    monkeypatch.setattr(act24_population, "project_units", lambda u, **kw: u)
    monkeypatch.setattr(cg_anchor, "anchor_factors", lambda df, y: {"400p": 1.0})
    out = act24_population.mid_gains_factors(tail_units, alpha=1.5, top_premium=0.01,
                                             ded_params={}, cal_tax_year=2023, years=[2027])
    assert out == {2027: {"400p": 1.0}}
    assert seen["top_premium"] == 0.01


def test_calibrated_base_passes_its_basis_to_every_call(monkeypatch, tail_units):
    """``CalibratedBase`` forwards the deduction params, tax year and store it
    was loaded with, so a chain step cannot re-score on another basis (C3)."""
    calls = []
    monkeypatch.setattr(act24_population, "build_units",
                        lambda base, **kw: calls.append(("build", base, kw)) or (base, 1.0))
    monkeypatch.setattr(act24_population, "project_units",
                        lambda u, **kw: calls.append(("project", u, kw)) or u)
    monkeypatch.setattr(cg_anchor, "apply_anchor_factors",
                        lambda df, f: calls.append(("anchor", df, f)) or df)
    store = object()
    base = act24_population.CalibratedBase(tail_units, {"d": 1}, 2023, store)

    units, _ = base.units(alpha=1.5, top_premium=0.01, enrich=True)
    assert calls[0][2] == {"alpha": 1.5, "top_premium": 0.01, "ded_params": {"d": 1},
                           "cal_tax_year": 2023, "enrich": True, "spread": "soi", "store": store}
    base.projected(units, year=2027, top_premium=0.01)
    assert [c[0] for c in calls] == ["build", "project"]          # no factors: no anchoring
    base.projected(units, year=2028, top_premium=0.01, macro_shock="moderate",
                   gains_factors={"400p": 1.2})
    assert calls[2][2] == {"year": 2028, "top_premium": 0.01, "macro_shock": "moderate",
                           "growth_z": 0.0, "store": store}
    assert calls[3][0] == "anchor" and calls[3][2] == {"400p": 1.2}
