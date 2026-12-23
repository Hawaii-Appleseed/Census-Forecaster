"""Integration tests for project_tax_units_forward.

Tests the full pipeline: income scaling → Hawaii tax recalc →
federal credit recalc → RevenueEstimator consumption.

These tests require census_forecaster panel data (bundled in-repo)
but do NOT require local PUMS files or Census API keys.
"""
from __future__ import annotations

import pandas as pd
import pytest
from tax_modeler.projection.options import CboAging
from tax_modeler.projection.tax_unit_projector import project_tax_units_forward
from tax_modeler.revenue.estimator import RevenueEstimator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tax_units() -> pd.DataFrame:
    """Synthetic tax units covering four filing statuses and three counties.

    Incomes span the full Hawaii bracket range so that bracket recalculation
    is exercised.  The high-income MFJ unit (Honolulu, $250k) is likely to
    switch to itemized deductions; the low-income single (Hawaii County, $18k)
    will stay on the standard deduction — so per-county deduction
    differentiation can be verified.
    """
    rows = [
        # Low-income single, Hawaii County — EITC eligible
        {
            "filing_status": "single",
            "income": 18_000.0,
            "earned_income": 18_000.0,
            "investment_income": 0.0,
            "num_dependents": 1,
            "num_qualifying_children": 1,
            "dependents": [{"age": 5, "relationship": "child", "months_in_home": 12}],
            "weight": 150,
            "county": "Hawaii",
        },
        # Mid-income head-of-household, Maui
        {
            "filing_status": "head_of_household",
            "income": 55_000.0,
            "earned_income": 55_000.0,
            "investment_income": 0.0,
            "num_dependents": 2,
            "num_qualifying_children": 2,
            "dependents": [
                {"age": 7, "relationship": "child", "months_in_home": 12},
                {"age": 10, "relationship": "child", "months_in_home": 12},
            ],
            "weight": 200,
            "county": "Maui",
        },
        # High-income MFJ, Honolulu — likely itemizer
        {
            "filing_status": "married_filing_jointly",
            "income": 250_000.0,
            "earned_income": 200_000.0,
            "investment_income": 50_000.0,
            "num_dependents": 0,
            "num_qualifying_children": 0,
            "dependents": [],
            "weight": 80,
            "county": "Honolulu",
        },
        # Mid-income MFJ with children, Honolulu
        {
            "filing_status": "married_filing_jointly",
            "income": 90_000.0,
            "earned_income": 90_000.0,
            "investment_income": 0.0,
            "num_dependents": 2,
            "num_qualifying_children": 2,
            "dependents": [
                {"age": 4, "relationship": "child", "months_in_home": 12},
                {"age": 8, "relationship": "child", "months_in_home": 12},
            ],
            "weight": 300,
            "county": "Honolulu",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_income_grows_after_projection():
    """All projected incomes must be >= base incomes (positive growth assumption)."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)

    assert "income_base_year" in proj.columns
    assert (proj["income"] >= proj["income_base_year"]).all(), (
        f"Some incomes shrank:\n{proj[['county', 'income_base_year', 'income']]}"
    )


def test_income_ci90_bounds_ordered():
    """90% CI bounds must be: low <= point estimate <= high."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)

    assert (proj["income_ci90_low"] <= proj["income"]).all()
    assert (proj["income"] <= proj["income_ci90_high"]).all()


def test_taxes_recalculated():
    """hi_tax_liability must be computed and have correct relative ordering."""
    base = _make_tax_units()
    assert "hi_tax_liability" not in base.columns  # input has no pre-computed tax

    proj = project_tax_units_forward(base, target_year=2026)

    assert "hi_tax_liability" in proj.columns
    assert proj["hi_tax_liability"].notna().all()

    # High-income MFJ ($250k) should pay more than low-income single ($18k).
    mfj_250k = proj[
        (proj["filing_status"] == "married_filing_jointly") &
        (proj["income_base_year"] > 200_000)
    ]
    single_18k = proj[proj["income_base_year"] < 20_000]
    assert mfj_250k["hi_tax_liability"].values[0] > single_18k["hi_tax_liability"].values[0]


def test_per_county_income_differentiation():
    """Honolulu and Hawaii County must receive different growth factors."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)

    honolulu_mask = proj["county"] == "Honolulu"
    hawaii_mask = proj["county"] == "Hawaii"

    hnl_ratio = (
        proj.loc[honolulu_mask, "income"].values /
        proj.loc[honolulu_mask, "income_base_year"].values
    )
    haw_ratio = (
        proj.loc[hawaii_mask, "income"].values /
        proj.loc[hawaii_mask, "income_base_year"].values
    )

    # Ratios must be finite and positive
    assert all(r > 0 for r in hnl_ratio)
    assert all(r > 0 for r in haw_ratio)

    # The two counties must have different growth factors (not identical)
    # Allow a small tolerance for floating-point coincidence.
    assert abs(hnl_ratio[0] - haw_ratio[0]) > 1e-6, (
        f"Honolulu and Hawaii County got identical growth factors: {hnl_ratio[0]:.6f}"
    )


def test_metadata_columns_present():
    """Projection metadata columns must be present and correctly populated."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026, method="ensemble")

    assert "projection_year" in proj.columns
    assert "projection_base_year" in proj.columns
    assert "projection_method" in proj.columns

    assert (proj["projection_year"] == 2026).all()
    assert (proj["projection_method"] == "ensemble").all()


def test_revenue_estimator_state_summary_valid():
    """state_summary() must return a valid dict with positive gross revenue.

    Note: projected net revenue can be *lower* than a naive standard-deduction
    base because the projector applies scaled itemized deductions, which are
    larger than the standard deduction for high-income filers.  We therefore
    test structure and gross-tax positivity rather than a direction comparison.
    """
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)
    summary = RevenueEstimator(proj).state_summary()

    for key in ("hi_net_tax_revenue", "hi_gross_tax_revenue",
                "total_income", "total_weighted_filers"):
        assert key in summary, f"Missing key {key!r} in state_summary()"

    assert summary["total_weighted_filers"] == pytest.approx(730, rel=0.01)
    assert summary["total_income"] > 0
    # The two high-income Honolulu units still owe gross tax before credits
    assert summary["hi_gross_tax_revenue"] > 0


def test_revenue_estimator_by_county():
    """by_county() must return differentiated per-county revenue."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)
    est = RevenueEstimator(proj)

    by_county = est.by_county()
    assert len(by_county) >= 3, "Expected at least 3 counties in output"

    # county is a regular column (not the index) — filter accordingly.
    hnl_row = by_county[by_county["county"] == "Honolulu"]
    assert len(hnl_row) == 1, f"Expected 1 Honolulu row, got {len(hnl_row)}"
    # Honolulu has two MFJ units; gross tax must be positive.
    assert hnl_row["hi_gross_tax"].iloc[0] > 0


def test_schema_preserved():
    """Output DataFrame must have the same columns as input (plus metadata)."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)

    for col in base.columns:
        assert col in proj.columns, f"Column {col!r} missing from projected output"

    # New columns added by projector
    for col in ["income_base_year", "income_ci90_low", "income_ci90_high",
                "projection_year", "projection_base_year", "projection_method"]:
        assert col in proj.columns, f"Expected new column {col!r} missing"


def test_empty_dataframe_passthrough():
    """Empty input should return an empty DataFrame without errors."""
    base = _make_tax_units()
    empty = base.iloc[:0].copy()
    proj = project_tax_units_forward(empty, target_year=2026)
    assert proj.empty


def test_no_county_column_uses_state_proxy():
    """Without a county column, all units should receive the Honolulu proxy factor."""
    base = _make_tax_units().drop(columns=["county"])
    proj = project_tax_units_forward(base, target_year=2026)

    ratios = proj["income"].values / proj["income_base_year"].values
    # All units must have received the same growth factor
    assert max(ratios) - min(ratios) < 1e-9, (
        f"Expected uniform growth factor without county, got varying ratios: {ratios}"
    )


# ---------------------------------------------------------------------------
# Year-aware credit recalculation (Phase 2 of EITC/CTC geo plan)
# ---------------------------------------------------------------------------

def _two_kid_30k_unit() -> pd.DataFrame:
    """A 2-child single filer at $30K EI — squarely in the EITC flat region.

    Uses PUMS-style RELSHIPP relationship codes (25 = biological child) and
    citizenship code 1 so that both CTC and EITC qualifying-child tests pass.
    The earned income exceeds the EITC phase-in point for 2 kids across all
    years and stays below the single-filer phaseout start for all years.
    """
    return pd.DataFrame([{
        "filing_status": "single",
        "income": 30_000.0,
        "earned_income": 30_000.0,
        "investment_income": 0.0,
        "num_dependents": 2,
        "num_qualifying_children": 2,
        # CTC uses ``dependents`` (string code path).
        "dependents": [
            {"age": 8, "relationship": "25", "citizenship": "1"},
            {"age": 12, "relationship": "25", "citizenship": "1"},
        ],
        # EITC uses ``dependents_details`` with integer codes.
        "dependents_details": [
            {"age": 8, "relationship": 25, "citizenship": 1},
            {"age": 12, "relationship": 25, "citizenship": 1},
        ],
    }])


def test_recalculate_ctc_refundable_cap_changes_by_year():
    """_recalculate_ctc must apply the target year's refundable-cap parameter."""
    from tax_modeler.projection.tax_unit_projector import _recalculate_ctc

    # HoH at $28k: income tax is small, so the per-child cap binds.
    df = _two_kid_30k_unit().assign(
        filing_status="head_of_household", income=28_000.0, earned_income=28_000.0,
    )

    out_2022 = _recalculate_ctc(df, tax_year=2022)
    out_2025 = _recalculate_ctc(df, tax_year=2025)

    # Tax before credits: 10% × (28k − SD) = 860 (TY2022) / 437.5 (TY2025).
    # Remainder vs 15% × (28k − 2.5k) = 3_825 vs cap: 2×1_500 / 2×1_700.
    assert out_2022["ctc_refundable"].iloc[0] == pytest.approx(3_000)
    assert out_2025["ctc_refundable"].iloc[0] == pytest.approx(3_400)
    assert out_2022["ctc_nonrefundable"].iloc[0] == pytest.approx(860)
    assert out_2025["ctc_nonrefundable"].iloc[0] == pytest.approx(437.5)
    # Max credit: $2,000/child (TY2022) → $2,200/child (TY2025).
    assert out_2022["ctc_total"].iloc[0] == pytest.approx(3_860)
    assert out_2025["ctc_total"].iloc[0] == pytest.approx(3_837.5)


def test_recalculate_eitc_grows_with_irs_parameter_indexing():
    """At the same nominal EI, EITC must be at least as large in TY 2025 as TY 2022.

    EI=$30k for 2 kids sits in the phaseout region for both years (single
    filer phaseout starts ~$20k). As the IRS inflates phaseout-start and
    max-credit each year, the credit at a fixed nominal EI strictly grows.
    """
    from tax_modeler.credits.eitc import calculate_eitc_for_tax_units

    df = _two_kid_30k_unit()
    out_2022 = calculate_eitc_for_tax_units(df, tax_year=2022)
    out_2025 = calculate_eitc_for_tax_units(df, tax_year=2025)

    e22 = out_2022["eitc_amount"].iloc[0]
    e25 = out_2025["eitc_amount"].iloc[0]
    assert e22 > 0
    assert e25 > e22, f"Expected EITC TY2025 > TY2022 at fixed $30K EI; got 2022={e22:.2f}, 2025={e25:.2f}"


def test_earned_and_investment_income_follow_income_growth():
    """Credit inputs grow with each unit's income, not left in base-year dollars."""
    base = _make_tax_units()
    proj = project_tax_units_forward(base, target_year=2026)
    ratio = proj["income"] / proj["income_base_year"]
    assert proj["earned_income"].tolist() == pytest.approx((base["earned_income"] * ratio).tolist())
    assert proj["investment_income"].tolist() == pytest.approx((base["investment_income"] * ratio).tolist())
    # Growth actually happened, so the check is not vacuous.
    assert (ratio > 1.0).all()


def test_zero_income_unit_takes_county_median_ratio():
    from tax_modeler.projection.tax_unit_projector import _scale_credit_income_inputs

    df = pd.DataFrame({
        "county": ["Maui", "Maui", "Maui"],
        "income_base_year": [100.0, 200.0, 0.0],
        "income": [110.0, 230.0, 0.0],
        "earned_income": [100.0, 200.0, 50.0],
        "investment_income": [0.0, 0.0, 0.0],
    })
    out = _scale_credit_income_inputs(df.copy(), df, use_cbo_components=False)
    assert out["earned_income"].tolist() == pytest.approx([110.0, 230.0, 50.0 * 1.125])


# ---------------------------------------------------------------------------
# SPM money income (spm_money_income)
# ---------------------------------------------------------------------------

def _with_tci(df: pd.DataFrame) -> pd.DataFrame:
    """Give each unit a TCI above ``income`` (untaxed transfers, employer FICA)."""
    out = df.copy()
    out["total_cash_income"] = out["income"] * 1.1
    return out


def test_spm_money_income_equals_tci_at_zero_growth(monkeypatch):
    import tax_modeler.projection.tax_unit_projector as tup

    monkeypatch.setattr(
        tup, "_fetch_growth_factor",
        lambda *a, **k: tup._GrowthFactorResult(1.0, 1.0, 1.0),
    )
    proj = project_tax_units_forward(_with_tci(_make_tax_units()), target_year=2028)
    assert proj["spm_money_income"].tolist() == pytest.approx(proj["total_cash_income"].tolist())


def test_spm_money_income_ages_with_income_and_tci_stays_put():
    """Aged money income = TCI + the dollars aging added; TCI itself is untouched
    because quintile binning ranks on it."""
    base = _with_tci(_make_tax_units())
    proj = project_tax_units_forward(base, target_year=2028)
    growth = proj["income"] - proj["income_base_year"]
    assert (growth > 0).all()
    assert sorted(proj["total_cash_income"]) == pytest.approx(sorted(base["total_cash_income"]))
    assert proj["spm_money_income"].tolist() == pytest.approx(
        (proj["total_cash_income"] + growth).tolist())


def test_cbo_path_money_income_adds_growth_not_the_decomposition_gap():
    """At zero growth CBO aging must move neither a retiree's ``income`` (the
    decomposition once counted full Social Security and SSI, which ``income``
    holds at 85% and not at all) nor money income (TCI already has both)."""
    from tax_modeler.loaders.pums_loader import PUMS_INCOME_DOLLAR_YEAR

    base = _with_tci(_make_tax_units())
    base["primary_wagp"] = base["earned_income"]
    retiree = {
        "filing_status": "single", "income": 8_500.0, "earned_income": 0.0,
        "investment_income": 0.0, "num_dependents": 0, "num_qualifying_children": 0,
        "dependents": [], "weight": 90, "county": "Honolulu",
        "primary_wagp": 0.0, "primary_ssp_full": 10_000.0, "primary_ssip": 3_000.0,
        "total_cash_income": 13_000.0,
    }
    base = pd.concat([base, pd.DataFrame([retiree])], ignore_index=True)

    proj = project_tax_units_forward(base, target_year=PUMS_INCOME_DOLLAR_YEAR, cbo_aging=CboAging())
    assert proj["spm_money_income"].tolist() == pytest.approx(proj["total_cash_income"].tolist())
    assert proj["income"].tolist() == pytest.approx(proj["income_base_year"].tolist())


def test_cbo_path_money_income_ages_the_transfers_income_leaves_out():
    """Money income grows on every dollar of the retiree's TCI: ``income``'s 85%
    of Social Security through the decomposition, and the untaxed 15%, SSI and
    public assistance at the same retirement rate. Left in base-year dollars
    they would sink behind the target-year poverty line."""
    from tax_modeler.calibration.cbo_aging import DEFAULT_HAWAII_FACTORS, load_cbo_rates
    from tax_modeler.loaders.pums_loader import PUMS_INCOME_DOLLAR_YEAR

    retiree = {
        "filing_status": "single", "income": 8_500.0, "earned_income": 0.0,
        "investment_income": 0.0, "num_dependents": 0, "num_qualifying_children": 0,
        "dependents": [], "weight": 90, "county": "Honolulu",
        "primary_wagp": 0.0, "primary_ssp": 8_500.0, "primary_ssp_full": 10_000.0,
        "primary_ssip": 3_000.0, "primary_pap": 500.0, "total_cash_income": 13_500.0,
    }
    proj = project_tax_units_forward(
        pd.DataFrame([retiree]), target_year=PUMS_INCOME_DOLLAR_YEAR + 3,
        cbo_aging=CboAging(),
    )
    rates = load_cbo_rates()
    f = rates.factor("retirement", PUMS_INCOME_DOLLAR_YEAR + 3) / rates.factor(
        "retirement", PUMS_INCOME_DOLLAR_YEAR)
    f = 1.0 + DEFAULT_HAWAII_FACTORS["retirement"] * (f - 1.0)
    assert f > 1.0
    assert proj["income"].iloc[0] == pytest.approx(8_500.0 * f)
    assert proj["spm_money_income"].iloc[0] == pytest.approx(13_500.0 * f)


def test_growth_runs_from_the_incomes_dollar_year_not_the_latest_vintage():
    """The factor scales incomes in PUMS dollars (_DEFAULT_BASE_YEAR), so it must start there whatever the panel's
    latest year is. It used to start at the latest year: harmless while both were 2024, a lost year of growth once the
    2025 ACS vintage arrived."""
    from tax_modeler.projection import tax_unit_projector as p
    from tax_modeler.projection.revenue_projection import project_revenue_per_filer

    y0 = p._DEFAULT_BASE_YEAR
    last = int(project_revenue_per_filer(target_year=y0 + 3, geoid="15003", method="ensemble",
                                         anchor_year=None).anchor_year)
    observed = {y: project_revenue_per_filer(target_year=y, geoid="15003", method="ensemble",
                                             anchor_year=y).anchor_income for y in range(y0, last + 1)}
    assert p._fetch_growth_factor("15003", None, y0, "ensemble").factor == pytest.approx(1.0)
    for y in range(y0 + 1, last + 1):                         # observed years: their own ratio to the dollar year
        assert p._fetch_growth_factor("15003", None, y, "ensemble").factor == pytest.approx(observed[y] / observed[y0])
    target = last + 2                                         # beyond the panel: the projection from its last year
    projected = project_revenue_per_filer(target_year=target, geoid="15003", method="ensemble",
                                          anchor_year=None).projected_income
    assert p._fetch_growth_factor("15003", None, target, "ensemble").factor == pytest.approx(projected / observed[y0])


def test_growth_z_moves_income_to_the_interval_bounds():
    """±1.645 standard errors are the 90% bounds the projector already reports;
    0 is the point estimate, and the other growth paths refuse a shift."""
    base = _make_tax_units()
    mid = project_tax_units_forward(base, target_year=2029)
    for z, bound in ((-1.645, "income_ci90_low"), (1.645, "income_ci90_high")):
        moved = project_tax_units_forward(base, target_year=2029, growth_z=z)
        assert moved["income"].tolist() == pytest.approx(mid[bound].tolist())
        assert moved[bound].tolist() == pytest.approx(mid[bound].tolist())   # the interval stays
    one = project_tax_units_forward(base, target_year=2029, growth_z=1.0)
    assert (one["income"] > mid["income"]).all() and (one["income"] < mid["income_ci90_high"]).all()
    with pytest.raises(ValueError, match="growth_z"):
        project_tax_units_forward(base, target_year=2029, growth_z=1.0, cbo_aging=CboAging())
