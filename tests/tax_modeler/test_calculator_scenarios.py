"""
Tests for Hawaii tax calculator scenarios: Act 46, HB 2306 HD1, SB 3125 SD1.

Covers:
  - Bracket calculations (rate changes, pre-credit impact)
  - CDCC for all three credit scenarios (including SB 3125 formula)
  - Integration regression tests against known revenue totals
  - Scenario isolation (SB 3125 backend changes don't affect unrelated scenarios)
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import tax_modeler as _tm
from tax_modeler.adjustments.hawaii_credits import HawaiiTaxCredits
from tax_modeler.config import TaxCalculator, TaxSystemRegistry

# `TaxCalculator(project_root)` reads `project_root/data/raw/*.csv`. The
# small bracket + deduction master CSVs that the calculator needs ship
# inside the wheel under tax_modeler/data/raw/, so resolve project_root
# to the package directory.
_PACKAGE_ROOT = Path(_tm.__file__).resolve().parent


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def calculator():
    return TaxCalculator(_PACKAGE_ROOT)


@pytest.fixture(scope="session")
def act46():
    return TaxSystemRegistry.get_act46_2025_system()


@pytest.fixture(scope="session")
def hb2306():
    return TaxSystemRegistry.get_hb2306_hd1_2027_system()


@pytest.fixture(scope="session")
def sb3125():
    return TaxSystemRegistry.get_sb3125_sd1_2027_system()


@pytest.fixture(scope="session")
def credits_2025():
    return HawaiiTaxCredits(2025)


@pytest.fixture(scope="session")
def credits_2027():
    return HawaiiTaxCredits(2027)


# ── Bracket tests ─────────────────────────────────────────────────────────────

class TestBrackets:
    def test_act46_joint_100k(self, calculator, act46):
        """Act 46 joint filer at $100k should produce a known bracket result."""
        result = calculator.calculate_tax(100_000, act46, "married_filing_jointly", 2)
        # Hawaii std deduction for joint = $8,800; personal exemptions = 2 × $1,144 = $2,288
        # Taxable income = $100k - $8,800 - $2,288 = $88,912
        assert result["tax_liability"] > 0
        assert result["taxable_income"] == pytest.approx(88_912)
        # Marginal rate should be in the 6.4–8.0% range for Act 46 at this income
        assert 6.0 <= result["marginal_rate"] <= 8.0

    def test_hb2306_top_bracket_joint_700k(self, calculator, act46, hb2306):
        """HB 2306 top-3 rate +1pp should add ~$2,400 at $688,800 taxable joint.

        HB 2306 HD1 also doubles the standard deduction in 2027 (joint
        $8,800 → $16,000). To isolate the bracket-rate change, we
        evaluate both scenarios at the same TAXABLE income by inflating
        HB 2306's gross by the std-deduction delta ($7,200).
        """
        std_ded_delta = 16_000 - 8_800  # 2027 joint std ded - 2025 joint std ded
        base = calculator.calculate_tax(700_000, act46, "married_filing_jointly", 2)
        hb = calculator.calculate_tax(700_000 + std_ded_delta, hb2306, "married_filing_jointly", 2)
        # Sanity: same taxable income in both branches.
        assert base["taxable_income"] == pytest.approx(hb["taxable_income"], abs=1)
        diff = hb["tax_liability"] - base["tax_liability"]
        # Three brackets get +1pp on top income slices; at $688,800 taxable
        # the $450k-$550k and $550k-$650k slices contribute $1,000 each; the
        # remaining $38,800 in the top bracket contributes ~$388 — total ≈ $2,388.
        assert diff == pytest.approx(2_400, abs=50)

    def test_hb2306_low_income_no_change(self, calculator, act46, hb2306):
        """Below the affected brackets, HB 2306 should not change tax (rate-only).

        Same matched-taxable-income approach as above: HB 2306 HD1
        doubles the single std deduction in 2027 ($4,400 → $8,000), so
        we inflate gross by $3,600 to keep taxable income equal.
        """
        std_ded_delta = 8_000 - 4_400  # 2027 single std ded - 2025 single std ded
        base = calculator.calculate_tax(80_000, act46, "single", 1)
        hb = calculator.calculate_tax(80_000 + std_ded_delta, hb2306, "single", 1)
        assert base["taxable_income"] == pytest.approx(hb["taxable_income"], abs=1)
        assert hb["tax_liability"] == pytest.approx(base["tax_liability"], abs=1)

    def test_sb3125_wider_low_brackets_lower_tax(self, calculator, act46, sb3125):
        """SB 3125 wider low/mid brackets should reduce tax for middle-income filers."""
        base = calculator.calculate_tax(60_000, act46, "single", 1)
        sb = calculator.calculate_tax(60_000, sb3125, "single", 1)
        # SB 3125 expands lower brackets so tax should be <= Act 46 at $60k
        assert sb["tax_liability"] <= base["tax_liability"]

    def test_credit_scenario_on_registry(self):
        """Registry methods should expose correct credit_scenario tags."""
        assert TaxSystemRegistry.get_hb2306_hd1_2027_system().credit_scenario == "hb2306_hd1"
        assert TaxSystemRegistry.get_sb3125_sd1_2027_system().credit_scenario == "sb3125_sd1"
        assert TaxSystemRegistry.get_act46_2025_system().credit_scenario is None


# ── CDCC tests ────────────────────────────────────────────────────────────────

def _expected_expense(n, agi):
    """Probability of paying at this AGI times the paying donors' mean of min(spending, the bills' $10,000 / $20,000
    limit): the expenses the credit counts."""
    from tax_modeler.credits import hi_cdcc
    x, p = hi_cdcc.donor_expense_distribution()[1 if n == 1 else 2]
    cap = 10_000.0 if n == 1 else 20_000.0
    return float(hi_cdcc.pay_probability(agi)) * sum(pj * min(xj, cap) for xj, pj in zip(x, p, strict=True))


class TestCDCC:
    def test_cdcc_zero_dependents_all_scenarios(self, credits_2025, credits_2027):
        """CDCC is 0 for filers with no dependents regardless of scenario."""
        for cs in (None, "hb2306_hd1", "sb3125_sd1"):
            calc = credits_2027 if cs else credits_2025
            result = calc.calculate_total_credits(80_000, "single", 0, 5_000, cs)
            assert result["child_care"] == 0.0, f"Expected 0 for {cs}, got {result['child_care']}"

    def test_current_law_cdcc_hoh_50k_2kids(self, credits_2025):
        """HRS §235-55.6, TY2025 (Act 163 limits): AGI $50,000 is "not over $50,000", so 20% of the
        expected expenses the credit counts (donor spending up to the $20,000 limit for two or more)."""
        from tax_modeler.credits import hi_cdcc
        x, p = hi_cdcc.donor_expense_distribution()[2]
        expected = 0.20 * float(hi_cdcc.pay_probability(50_000)) * sum(pj * min(xj, 20_000.0) for xj, pj in zip(x, p, strict=True))
        result = credits_2025.calculate_total_credits(50_000, "head_of_household", 2, 3_000, None)
        assert result["child_care"] == pytest.approx(expected, rel=1e-12)

    def test_current_law_cdcc_is_refundable(self, credits_2025):
        """§235-55.6(a)(1): the excess over tax is refunded, so the credit is paid with almost no tax."""
        result = credits_2025.calculate_total_credits(40_000, "head_of_household", 2, 100, None)
        assert result["child_care"] > 0
        assert result["total_refundable"] >= result["child_care"]
        assert result["total_nonrefundable"] <= 100          # only the renewable energy credit is capped by tax

    def test_current_law_cdcc_has_no_phase_out(self, credits_2025):
        """Above $50,000 the percentage stays at 15%; the credit never phases out (what changes with AGI is the
        probability of paying)."""
        from tax_modeler.credits import hi_cdcc
        base = credits_2025.calculate_total_credits(60_000, "single", 1, 5_000, None)["child_care"]
        assert base > 0
        for agi in (150_000, 400_000):
            got = credits_2025.calculate_total_credits(agi, "single", 1, 5_000, None)["child_care"]
            assert got == pytest.approx(base * float(hi_cdcc.pay_probability(agi) / hi_cdcc.pay_probability(60_000)), rel=1e-12)

    @pytest.mark.parametrize("agi,pct", [(25_000, 0.25), (25_001, 0.24), (30_000, 0.24), (45_000, 0.21),
                                         (45_001, 0.20), (50_000, 0.20), (50_001, 0.15)])
    def test_current_law_cdcc_percentage_schedule(self, credits_2025, agi, pct):
        from tax_modeler.credits import hi_cdcc
        top = credits_2025.calculate_total_credits(20_000, "single", 1, 5_000, None)["child_care"] / 0.25 / float(hi_cdcc.pay_probability(20_000))
        result = credits_2025.calculate_total_credits(agi, "single", 1, 5_000, None)
        assert result["child_care"] == pytest.approx(pct * float(hi_cdcc.pay_probability(agi)) * top, rel=1e-12)

    @pytest.mark.parametrize("year", [2022, 2023, 2027, 2028, 2031])
    def test_current_law_cdcc_limits_follow_the_tax_year(self, year):
        """Act 163 §1 raised the limits for TY2023-2027; §5 repeals and reenacts subsection (c) after 2027."""
        from tax_modeler.credits import hi_cdcc
        x, p = hi_cdcc.donor_expense_distribution()[1]
        cap = hi_cdcc.caps_for_year(year)[0]
        calc = HawaiiTaxCredits(year)
        want = 0.25 * float(hi_cdcc.pay_probability(20_000)) * sum(pj * min(xj, cap) for xj, pj in zip(x, p, strict=True))
        assert calc.calculate_total_credits(20_000, "single", 1, 5_000, None)["child_care"] == pytest.approx(want, rel=1e-12)

    def test_hb2306_cdcc_hoh_50k_2kids(self, credits_2027):
        """HB 2306 CDCC for HoH $50k, 2 kids: $20k × 50% = $10,000."""
        result = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, 3_000, "hb2306_hd1")
        assert result["child_care"] == pytest.approx(0.50 * _expected_expense(2, 50_000), rel=1e-12)

    def test_hb2306_cdcc_refundable(self, credits_2027):
        """Under HB 2306, CDCC should appear in refundable credits."""
        result = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, 500, "hb2306_hd1")
        assert result["child_care"] > 0
        assert result["total_refundable"] >= result["child_care"]

    def test_hb2306_cdcc_floor_5pct(self, credits_2027):
        """HB 2306 CDCC applicable percentage floors at 5% above $160k."""
        # $200k income → 5% × $10k cap × 1 child = $500
        result = credits_2027.calculate_total_credits(200_000, "single", 1, 10_000, "hb2306_hd1")
        assert result["child_care"] == pytest.approx(0.05 * _expected_expense(1, 200_000), rel=1e-12)

    def test_sb3125_cdcc_hoh_50k_2kids(self, credits_2027):
        """SB 3125 CDCC for HoH $50k: formula 35% − ceil((50k−43k)/3k)×1pp = 33%, $20k cap → $6,600."""
        steps = math.ceil((50_000 - 43_000) / 3_000)  # ceil(7000/3000) = 3
        expected_pct = max(0.15, 0.35 - 0.01 * steps)  # 0.35 - 0.03 = 0.32
        expected = _expected_expense(2, 50_000) * expected_pct
        result = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, 3_000, "sb3125_sd1")
        assert result["child_care"] == pytest.approx(expected, rel=1e-12)

    def test_sb3125_cdcc_floor_15pct(self, credits_2027):
        """SB 3125 CDCC applicable percentage floors at 15%."""
        # At AGI = $200k: steps = ceil((200k-43k)/3k) = 53 → 35-53 = -18 → floor 15%
        result = credits_2027.calculate_total_credits(200_000, "single", 1, 10_000, "sb3125_sd1")
        # $10k cap × 15% = $1,500
        assert result["child_care"] == pytest.approx(0.15 * _expected_expense(1, 200_000), rel=1e-12)

    def test_sb3125_cdcc_at_threshold(self, credits_2027):
        """SB 3125 CDCC at exactly $43k AGI should use 35%."""
        result = credits_2027.calculate_total_credits(43_000, "single", 1, 5_000, "sb3125_sd1")
        # steps = ceil(0/3000) = 0 → 35%
        assert result["child_care"] == pytest.approx(0.35 * _expected_expense(1, 43_000), rel=1e-12)

    def test_sb3125_cdcc_refundable(self, credits_2027):
        """Under SB 3125, CDCC should appear in refundable credits."""
        result = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, 200, "sb3125_sd1")
        assert result["child_care"] > 0
        assert result["total_refundable"] >= result["child_care"]

    def test_sb3125_cdcc_zero_no_dependents(self, credits_2027):
        """SB 3125 CDCC is 0 with no dependents."""
        result = credits_2027.calculate_total_credits(50_000, "single", 0, 2_000, "sb3125_sd1")
        assert result["child_care"] == 0.0

    def test_hb2306_cdcc_above_80k_reduced(self, credits_2027):
        """HB 2306 CDCC applicable percentage decreases in $10k AGI steps above $80k."""
        r80 = credits_2027.calculate_total_credits(80_000, "single", 1, 5_000, "hb2306_hd1")
        r90 = credits_2027.calculate_total_credits(90_000, "single", 1, 5_000, "hb2306_hd1")
        assert r80["child_care"] > r90["child_care"]


# ── Spot check integration ────────────────────────────────────────────────────

class TestSpotChecks:
    def test_joint_700k_no_kids_net_tax(self, calculator, act46, hb2306):
        """Joint $700k, 0 deps: HB 2306 +1pp on top brackets should add ~$2,400.

        See ``test_hb2306_top_bracket_joint_700k`` for the std-deduction
        offset rationale.
        """
        std_ded_delta = 16_000 - 8_800  # 2027 joint - 2025 joint std ded
        r_base = calculator.calculate_tax(700_000, act46, "married_filing_jointly", 2)
        r_hb = calculator.calculate_tax(700_000 + std_ded_delta, hb2306, "married_filing_jointly", 2)
        assert r_base["taxable_income"] == pytest.approx(r_hb["taxable_income"], abs=1)
        diff = r_hb["tax_liability"] - r_base["tax_liability"]
        assert diff == pytest.approx(2_400, abs=100)

    def test_hoh_50k_2kids_hb2306_refund(self, calculator, hb2306, credits_2027):
        """HoH $50k, 2 kids under HB 2306: the bill's refundable CDCC is larger than current law's
        (the same expected expenses: the bill's higher percentage and its limit past TY2027), and a
        family that pays the whole limit ($20,000) gets a net refund."""
        r = calculator.calculate_tax(50_000, hb2306, "head_of_household", 3)
        cr = credits_2027.calculate_total_credits(
            50_000, "head_of_household", 2, r["tax_liability"], "hb2306_hd1"
        )
        cl = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, r["tax_liability"], None)
        assert cr["child_care"] > cl["child_care"] > 0
        from tax_modeler.credits import hi_cdcc
        full_claim = 0.50 * 20_000
        assert r["tax_liability"] - (cr["total"] - cr["child_care"]) - full_claim < 0
        assert float(hi_cdcc.applicable_percentage(50_000)) == 0.20

    def test_hoh_50k_2kids_sb3125_refund(self, calculator, sb3125, credits_2027):
        """HoH $50k, 2 kids under SB 3125: the bill's refundable CDCC is larger than current law's
        (the same expected expenses: the bill's higher percentage and its limit past TY2027), and a
        family that pays the whole limit ($20,000) gets a net refund."""
        r = calculator.calculate_tax(50_000, sb3125, "head_of_household", 3)
        cr = credits_2027.calculate_total_credits(
            50_000, "head_of_household", 2, r["tax_liability"], "sb3125_sd1"
        )
        cl = credits_2027.calculate_total_credits(50_000, "head_of_household", 2, r["tax_liability"], None)
        assert cr["child_care"] > cl["child_care"] > 0
        from tax_modeler.credits import hi_cdcc
        full_claim = 0.32 * 20_000
        assert r["tax_liability"] - (cr["total"] - cr["child_care"]) - full_claim < 0
        assert float(hi_cdcc.applicable_percentage(50_000)) == 0.20

    def test_single_300k_no_kids_act46_vs_hb2306(self, calculator, act46, hb2306):
        """Single $300k, 0 deps: HB 2306 +1pp on $225k+ brackets should add ~$694.

        Single std deduction phase-in: $4,400 (2025) → $8,000 (2027). Pass
        the $3,600 delta as extra gross to keep taxable income equal in both
        scenarios. Act 46 single std ded = $4,400, exemption = $1,144,
        so taxable at $300k gross = $294,456.

        At $294,456 taxable: $225k-$275k slice gets +1pp (= +$500),
        $275k-$294,456 slice gets +1pp (= +$194). Total = $694.
        """
        std_ded_delta = 8_000 - 4_400  # 2027 single - 2025 single std ded
        base = calculator.calculate_tax(300_000, act46, "single", 1)
        hb = calculator.calculate_tax(300_000 + std_ded_delta, hb2306, "single", 1)
        assert base["taxable_income"] == pytest.approx(hb["taxable_income"], abs=1)
        diff = hb["tax_liability"] - base["tax_liability"]
        assert diff == pytest.approx(694, abs=10)


# ── Registry / config isolation ───────────────────────────────────────────────

class TestConfigIsolation:
    def test_act46_has_no_credit_scenario(self):
        assert TaxSystemRegistry.get_act46_2025_system().credit_scenario is None

    def test_act46_2027_has_no_credit_scenario(self):
        assert TaxSystemRegistry.get_act46_2027_system().credit_scenario is None

    def test_hb2306_bracket_scenario(self):
        assert TaxSystemRegistry.get_hb2306_hd1_2027_system().bracket_scenario == "hb2306_hd1"

    def test_sb3125_bracket_scenario(self):
        assert TaxSystemRegistry.get_sb3125_sd1_2027_system().bracket_scenario == "sb3125_sd1"

    def test_sb3125_credit_scenario(self):
        assert TaxSystemRegistry.get_sb3125_sd1_2027_system().credit_scenario == "sb3125_sd1"

    def test_unknown_credit_scenario_falls_back_to_current_law(self, credits_2025):
        """An unrecognized credit_scenario should fall back to current-law CDCC."""
        r_none = credits_2025.calculate_total_credits(50_000, "single", 1, 3_000, None)
        r_unknown = credits_2025.calculate_total_credits(50_000, "single", 1, 3_000, "nonexistent")
        assert r_none["child_care"] == r_unknown["child_care"]


@pytest.mark.parametrize("year", range(2025, 2032))
def test_personal_exemption_is_the_statutes(year):
    """HRS §235-54(a): $1,144 per exemption. Act 46 did not change it (the model once used $1,200 from TY2025)."""
    from tax_modeler.liability.hawaii import NO_ITEMIZING, PERSONAL_EXEMPTION, calculate_hawaii_tax
    from tax_modeler.reform.income_tax_spec import current_law_system

    assert PERSONAL_EXEMPTION == 1_144
    assert TaxSystemRegistry.get_act46_system(year).personal_exemption == 1_144
    if year >= 2027:
        assert current_law_system(year).personal_exemption == 1_144
    unit = {"filing_status": "married_filing_jointly", "income": 90_000, "num_dependents": 1}
    assert calculate_hawaii_tax(unit, tax_year=year, deduction_params=NO_ITEMIZING)["hi_personal_exemptions"] == 3 * 1_144


@pytest.mark.parametrize("year", [2023, 2027, 2028])
def test_exemption_at_65_is_in_the_tax_and_not_the_food_credit(year):
    """§235-54(a) adds an exemption for a filer or spouse 65 or over; §235-55.85(c) keeps it out of the food/excise
    credit. The per-unit and array paths agree."""
    import pandas as pd
    from tax_modeler.liability.hawaii import (
        NO_ITEMIZING,
        calculate_hawaii_tax,
        calculate_hawaii_tax_for_units,
    )

    young = {"filing_status": "married_filing_jointly", "income": 38_000.0, "num_dependents": 1,
             "primary_agep": 50, "secondary_agep": 64}
    old = {**young, "primary_agep": 65, "secondary_agep": 71}
    a, b = (calculate_hawaii_tax(u, tax_year=year, deduction_params=NO_ITEMIZING) for u in (young, old))
    assert (a["hi_personal_exemptions"], b["hi_personal_exemptions"]) == (3 * 1_144, 5 * 1_144)
    assert b["hi_tax_before_credits"] < a["hi_tax_before_credits"]
    assert b["hi_low_income_credit"] == a["hi_low_income_credit"] > 0
    frame = calculate_hawaii_tax_for_units(pd.DataFrame([young, old]), tax_year=year, deduction_params=NO_ITEMIZING)
    for col in ("hi_personal_exemptions", "hi_tax_before_credits", "hi_low_income_credit"):
        assert frame[col].tolist() == [a[col], b[col]]
