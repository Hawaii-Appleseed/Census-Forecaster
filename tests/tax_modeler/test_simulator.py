"""Tax simulator, Python side (TAX_SIMULATOR_SCOPE.md phases 1-2).

Specs, inline schedules, the generalized behavioral response, presets, and
the population / scoring / web modules on a small synthetic population. The
browser kernel's parity with the real population is tests/simulator/.
"""
from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tax_modeler.calibration.cg_anchor import TOP_SHARE_1M, anchor_nltcg
from tax_modeler.config.tax_system_config import (
    TaxCalculator,
    TaxSystemRegistry,
    compare_systems,
)
from tax_modeler.credits import hi_cdcc
from tax_modeler.errors import ConfigError
from tax_modeler.reform import Reform, apply_reform
from tax_modeler.reform.income_tax_spec import (
    SPEC_STATUSES,
    IncomeTaxSpec,
    current_law_system,
    load_spec,
)
from tax_modeler.scenarios import behavioral_response
from tax_modeler.scenarios.behavioral_response import (
    BehavioralParams,
    apply_behavioral_response,
    apply_migration_response,
    apply_realization_response,
    estimate_pte_election_shift_M,
    top_rate_changes,
)
from tax_modeler.simulator.gains import CLASSES, ensure_gains_anchor, gains_classes
from tax_modeler.simulator.golden import (
    edge_specs,
    invalid_cg_specs,
    invalid_specs,
    random_cg_specs,
    random_specs,
    valid_edge_specs,
)
from tax_modeler.simulator.population import Population, frame_for, unit_arrays
from tax_modeler.simulator.presets import current_law_vintages, presets
from tax_modeler.simulator.scenarios import SCENARIOS
from tax_modeler.simulator.score import score_spec
from tax_modeler.simulator.systems import system_to_json
from tax_modeler.simulator.web import WEB_FORMAT_VERSION, pack, write_web_files

# Every test here runs on both tax calculators (CF_TAX_ENGINE; conftest.py), Rust where the extension is installed.
pytestmark = pytest.mark.usefixtures("tax_engine")

REPO = Path(__file__).resolve().parents[2]
YEARS = (2027, 2028, 2029, 2030, 2031)
SCHED = {"single": [[0, 1.4], [14_400, 2.5], [48_000, 7.2], [500_000, 14.0]],
         "head_of_household": {"scale": "single", "factor": 1.5},
         "married_filing_jointly": {"scale": "single", "factor": 2.0}}


@pytest.fixture(scope="module")
def calc():
    return TaxCalculator()


def spec(**kw):
    return IncomeTaxSpec.from_dict({"name": "t", "first_year": 2027, **kw})


# ---------------------------------------------------------------------------
# spec parsing
# ---------------------------------------------------------------------------

class TestSpecParsing:

    def test_derived_statuses_scale_floors(self):
        s = spec(income_tax={"brackets": SCHED})
        (start, b), = s.brackets
        assert start == 2027
        assert b["head_of_household"] == ((0, 1.4), (21_600, 2.5), (72_000, 7.2), (750_000, 14.0))
        assert b["married_filing_jointly"][-1] == (1_000_000, 14.0)

    @pytest.mark.parametrize("d", edge_specs() + random_specs(12) + random_cg_specs(4),
                             ids=lambda d: d["name"])
    def test_round_trip(self, d):
        s = IncomeTaxSpec.from_dict(d)
        assert IncomeTaxSpec.from_dict(s.to_dict()) == s
        assert IncomeTaxSpec.from_dict(json.loads(json.dumps(s.to_dict()))) == s

    @pytest.mark.parametrize("d", invalid_specs(), ids=lambda d: json.dumps(d)[:60])
    def test_rejects_invalid(self, d):
        with pytest.raises(ConfigError):
            IncomeTaxSpec.from_dict(d)

    def test_golden_spec_lists(self):
        # the kernel's fixtures: every invalid capital-gains spec is in the
        # invalid list, and the unusual valid ones parse here too
        assert all(d in invalid_specs() for d in invalid_cg_specs())
        for d in valid_edge_specs():
            IncomeTaxSpec.from_dict(d)
        # the random plans with gains leave the bracket-only ones as they were
        assert [d["name"] for d in random_specs(12)] == [f"random_{i}" for i in range(12)]
        assert all("capital_gains_rate" not in d["income_tax"] for d in random_specs(12))
        assert all("capital_gains_rate" in d["income_tax"] for d in random_cg_specs(4))

    def test_nothing_changed(self):
        s = spec()
        assert not s.changes_anything
        assert s.system_for(2029) == current_law_system(2029)

    def test_load_yaml_example(self):
        s = load_spec(REPO / "reforms/examples/top_rate_14.yaml")
        assert s.name == "top_rate_14" and len(s.brackets) == 2

    @pytest.mark.parametrize("v, want", [(9, 9.0), (9.0, 9.0), (0, 0.0), (99.99, 99.99),
                                         ("ordinary", "ordinary"), ("current_law", None)])
    def test_capital_gains_rate(self, v, want):
        s = spec(income_tax={"capital_gains_rate": v})
        assert s.capital_gains_rate == want
        assert IncomeTaxSpec.from_dict(s.to_dict()) == s
        assert IncomeTaxSpec.from_dict(json.loads(json.dumps(s.to_dict()))) == s
        # a gains-only spec changes something (else it would silently score zero)
        assert s.changes_anything == (want is not None)
        assert (s.system_for(2027) == current_law_system(2027)) == (want is None)

    @pytest.mark.parametrize("v", [-1, 100, 100.0, "9", True, None, "repeal", "Ordinary",
                                   {"rate": 9}, [9], float("nan"), float("inf")],
                             ids=repr)
    def test_capital_gains_rate_rejects(self, v):
        with pytest.raises(ConfigError, match="capital_gains_rate"):
            spec(income_tax={"capital_gains_rate": v})


# ---------------------------------------------------------------------------
# systems
# ---------------------------------------------------------------------------

class TestSystems:

    def test_current_law_before_first_year(self):
        s = IncomeTaxSpec.from_dict({"name": "t", "first_year": 2029,
                                     "income_tax": {"brackets": SCHED, "personal_exemption": 2_400}})
        assert s.system_for(2028) == current_law_system(2028)
        cfg = s.system_for(2029)
        assert cfg.personal_exemption == 2_400
        assert cfg.brackets["Single_Married_Separate"][-1] == (500_000, 14.0)
        assert cfg.bracket_scenario is None and cfg.credit_scenario is None

    def test_inline_schedule_scores_like_the_csv(self, calc):
        """A spec restating current law's vintages taxes every unit exactly as
        the CSV-backed system does."""
        s = spec(income_tax={"bracket_vintages": current_law_vintages(calc)})
        units = _units(200, seed=3)
        for y in YEARS:
            a = calc.unit_liabilities(units, current_law_system(y))["net"]
            b = calc.unit_liabilities(units, s.system_for(y))["net"]
            np.testing.assert_array_equal(a, b)
            for fs in ("single", "married_filing_jointly", "head_of_household",
                       "married_filing_separately"):
                pd.testing.assert_frame_equal(calc.brackets_for(current_law_system(y), fs)
                                              [["income_min", "rate", "rate_decimal"]],
                                              calc.brackets_for(s.system_for(y), fs)
                                              [["income_min", "rate", "rate_decimal"]],
                                              check_dtype=False)   # CSV floors load as int

    def test_married_separate_uses_single(self, calc):
        cfg = spec(income_tax={"brackets": SCHED}).system_for(2027)
        pd.testing.assert_frame_equal(calc.brackets_for(cfg, "married_filing_separately"),
                                      calc.brackets_for(cfg, "single"))

    def test_sub_one_percent_rates_are_percent(self, calc):
        """The old 'rate > 1 means percent' guess read 0.5% as 50%."""
        low = {fs: [[0, 0.5], [100_000, 0.9]] for fs in SPEC_STATUSES}
        cfg = spec(income_tax={"brackets": low}).system_for(2027)
        t = calc.calculate_tax(150_000, cfg, "single", num_exemptions=1, deduction_override=0)
        taxable = 150_000 - cfg.personal_exemption
        assert t["tax_liability"] == pytest.approx(100_000 * 0.005 + (taxable - 100_000) * 0.009)
        np.testing.assert_allclose(calc.brackets_for(cfg, "single")["rate_decimal"], [0.005, 0.009])

    def test_standard_deduction_override(self, calc):
        sd = {"single": 1_000, "head_of_household": 2_000, "married_filing_jointly": 3_000}
        cfg = spec(income_tax={"standard_deduction": sd}).system_for(2031)
        assert calc.standard_deduction_for(cfg, "married_filing_separately") == 1_000
        assert calc.standard_deduction_for(cfg, "married_filing_jointly") == 3_000
        # brackets still current law's TY2031 vintage
        pd.testing.assert_frame_equal(calc.brackets_for(cfg, "single"),
                                      calc.brackets_for(current_law_system(2031), "single"))

    def test_system_to_json_rejects_unmodeled_credits(self, calc):
        with pytest.raises(ValueError, match="credit_scenario"):
            system_to_json(TaxSystemRegistry.get_hb2306_hd1_system(2027), calc)

    def test_capital_gains_rate_systems(self, calc):
        for y in YEARS:
            cl = current_law_system(y)
            assert (cl.cg_alt_tax, cl.capital_gains_rate_pct) == ("statute", 7.25)
            assert system_to_json(cl, calc)["capital_gains_rate"] == 7.25
        s9 = spec(first_year=2029, income_tax={"capital_gains_rate": 9})
        assert s9.system_for(2028) == current_law_system(2028)
        c = s9.system_for(2029)
        assert (c.cg_alt_tax, c.capital_gains_rate_pct, c.cg_alt_rate) == ("statute", 9.0, 0.09)
        assert c.brackets is None and c.bracket_year == current_law_system(2029).bracket_year
        o = spec(income_tax={"capital_gains_rate": "ordinary"}).system_for(2027)
        assert o.capital_gains_rate_pct is None and o.cg_alt_rate is None
        assert system_to_json(o, calc)["capital_gains_rate"] == "ordinary"


# ---------------------------------------------------------------------------
# Reform integration
# ---------------------------------------------------------------------------

class TestReform:

    def test_scored_against_act24(self, calc):
        r = Reform.from_dict({"name": "pe", "first_year": 2027,
                              "income_tax": {"personal_exemption": 2_400}})
        units = _units(300, seed=5)
        res = apply_reform(units, r, year=2027, calculator=calc)
        assert res.baseline_system.name == "sb3125_cd2_2027"
        assert res.revenue_delta_millions < 0
        direct = compare_systems(units, current_law_system(2027), r.tax_system_factory(2027), calc)
        assert res.revenue_delta_millions == pytest.approx(direct.iloc[2]["revenue_millions"])

    def test_round_trip_and_compose(self):
        r = Reform.from_dict({"name": "pe", "first_year": 2028,
                              "income_tax": {"personal_exemption": 2_400}})
        assert Reform.from_dict(r.to_dict()).income_tax == r.income_tax
        c = Reform.compose(Reform(name="other"), r)
        assert c.income_tax == r.income_tax
        assert c.baseline_factory(2028).name == "sb3125_cd2_2028"

    def test_not_both(self):
        with pytest.raises(ConfigError):
            Reform.from_dict({"name": "x", "tax_system": "act46", "first_year": 2027,
                              "income_tax": {}})

    def test_direct_construction_is_scored_like_from_dict(self, calc):
        s = IncomeTaxSpec.from_dict({"name": "pe", "first_year": 2027,
                                     "income_tax": {"personal_exemption": 2_400}})
        direct = Reform(name="pe", income_tax=s)
        loaded = Reform.from_dict(s.to_dict())
        assert direct.changes_taxes and direct.baseline_factory(2027).name == "sb3125_cd2_2027"
        units = _units(300, seed=5)
        a = apply_reform(units, direct, year=2027, calculator=calc).revenue_delta_millions
        b = apply_reform(units, loaded, year=2027, calculator=calc).revenue_delta_millions
        assert a == b < 0
        with pytest.raises(ConfigError):
            Reform(name="pe", income_tax=s, tax_system_factory=TaxSystemRegistry.get_act46_system)

    def test_composed_reform_round_trips(self):
        r = Reform.from_dict({"name": "t", "first_year": 2027, "income_tax": {"personal_exemption": 2_400}})
        c = Reform.compose(r, Reform(name="snap", benefit_overrides={"snap": {"x": 1}}))
        back = Reform.from_dict(c.to_dict())
        assert back.name == c.name == "composed:t+snap"
        assert back.income_tax == r.income_tax and back.changes_taxes

    def test_unknown_keys_rejected(self):
        with pytest.raises(ConfigError, match="behaviour"):
            Reform.from_dict({"name": "t", "first_year": 2027, "income_tax": {}, "behaviour": ["static"]})

    def test_act24_alias(self):
        assert Reform.from_dict({"name": "a", "tax_system": "act24"}).tax_system_factory(2027).name \
            == "sb3125_cd2_2027"


# ---------------------------------------------------------------------------
# behavioral response, generalized
# ---------------------------------------------------------------------------

def _units(n, seed=0, top=False):
    rng = np.random.default_rng(seed)
    statuses = np.array(["single", "married_filing_jointly", "head_of_household",
                         "married_filing_separately"])
    income = rng.lognormal(11, 1.2, n)
    if top:
        income[: n // 4] = rng.uniform(400_000, 5_000_000, n // 4)
    return pd.DataFrame({
        "income": income, "filing_status": statuses[rng.integers(0, 4, n)],
        "num_dependents": rng.integers(0, 4, n), "weight": rng.uniform(1, 50, n),
        "hi_itemized_deduction": rng.uniform(0, 1, n) * income * 0.2,
        "synthetic_cg_share": np.where(rng.random(n) < 0.2, rng.uniform(0, 0.8, n), 0.0),
    })


class TestBehavioralGeneralized:

    def test_act24_top_rate_changes_are_the_sb3125_constants(self, calc):
        for y in YEARS:
            ch = top_rate_changes(TaxSystemRegistry.get_act46_system(y),
                                  TaxSystemRegistry.get_sb3125_cd2_system(y), calc)
            assert {fs: round(pp, 12) for fs, (pp, _, _) in ch.items()} == {fs: 2.0 for fs in ch}
            assert {fs: floor for fs, (_, floor, _) in ch.items()} == {
                "single": 500_000, "married_filing_jointly": 1_000_000,
                "head_of_household": 750_000, "married_filing_separately": 500_000,
                "qualifying_widow": 1_000_000}

    @pytest.mark.parametrize("year", YEARS)
    def test_migration_matches_the_constant_form_for_act24(self, calc, year):
        units = _units(4_000, seed=year, top=True)
        p = BehavioralParams.mid()
        const = apply_migration_response(units, p, target_year=year)
        derived = apply_migration_response(
            units, p, target_year=year, baseline_cfg=TaxSystemRegistry.get_act46_system(year),
            scenario_cfg=TaxSystemRegistry.get_sb3125_cd2_system(year), calculator=calc)
        np.testing.assert_array_equal(const["weight"], derived["weight"])
        assert (const["weight"] < units["weight"]).any()

    def test_rate_cuts_do_not_migrate(self, calc):
        units = _units(2_000, seed=1, top=True)
        cut = {"single": [[0, 1.4], [500_000, 9.0]], "head_of_household": {"scale": "single", "factor": 1.5},
               "married_filing_jointly": {"scale": "single", "factor": 2.0}}
        out = apply_migration_response(units, BehavioralParams.high(), target_year=2029,
                                       baseline_cfg=current_law_system(2029),
                                       scenario_cfg=spec(income_tax={"brackets": cut}).system_for(2029),
                                       calculator=calc)
        np.testing.assert_array_equal(out["weight"], units["weight"])

    def test_high_new_top_bracket_moves_only_those_above_it(self, calc):
        vint = current_law_vintages(calc)
        for v in vint:
            for rows in v["brackets"].values():
                rows.append([rows[-1][0] + 1_000_000, 15.0])     # 15% from floor+$1M
        cfg = spec(income_tax={"bracket_vintages": vint}).system_for(2027)
        units = _units(4_000, seed=2, top=True)
        out = apply_migration_response(units, BehavioralParams.mid(), target_year=2027,
                                       baseline_cfg=current_law_system(2027), scenario_cfg=cfg,
                                       calculator=calc)
        moved = out["weight"].to_numpy() != units["weight"].to_numpy()
        floors = units["filing_status"].map({"single": 1_500_000, "married_filing_separately": 1_500_000,
                                             "head_of_household": 1_750_000,
                                             "married_filing_jointly": 2_000_000}).to_numpy()
        np.testing.assert_array_equal(moved, units["income"].to_numpy() >= floors)

    def test_pte_matches_the_constant_form_for_act24(self, calc):
        units = _units(3_000, seed=4, top=True)
        p = dataclasses.replace(BehavioralParams.mid(), pte_capture=0.5)
        const = estimate_pte_election_shift_M(units, p)
        derived = estimate_pte_election_shift_M(
            units, p, baseline_cfg=TaxSystemRegistry.get_act46_system(2027),
            scenario_cfg=TaxSystemRegistry.get_sb3125_cd2_system(2027), calculator=calc)
        for k in const:
            assert derived[k] == pytest.approx(const[k], rel=1e-12)

    def test_first_year_starts_the_phase_in(self, calc):
        units = _units(3_000, seed=6, top=True)
        cl_2029 = current_law_vintages(calc)[1]["brackets"]
        top = spec(first_year=2029, income_tax={"brackets": {
            fs: rows[:-1] + [[rows[-1][0], 14.0]] for fs, rows in cl_2029.items()}})
        p = BehavioralParams.mid()
        a, _ = apply_behavioral_response(units, p, target_year=2029, baseline_cfg=top.baseline_for(2029),
                                         scenario_cfg=top.system_for(2029), calculator=calc,
                                         bill_effective_year=2029)
        b, _ = apply_behavioral_response(units, p, target_year=2029, baseline_cfg=top.baseline_for(2029),
                                         scenario_cfg=top.system_for(2029), calculator=calc,
                                         bill_effective_year=2027)
        # year one of the phase-in loses less than year three
        assert (a["weight"] >= b["weight"]).all() and (a["weight"] > b["weight"]).any()

    def test_phase_in_starts_when_the_top_rate_rises(self, calc):
        # The same law, written from 2027 (current law until 2029) or from
        # 2029, loses the same filers in every year.
        cl = current_law_vintages(calc)
        top15 = {fs: rows[:-1] + [[rows[-1][0], 15.0]] for fs, rows in cl[1]["brackets"].items()}
        early = spec(name="early", first_year=2027,
                     income_tax={"bracket_vintages": [cl[0], {"from": 2029, "brackets": top15}]})
        late = spec(name="late", first_year=2029, income_tax={"brackets": top15})
        units = _units(3_000, seed=8, top=True)
        p = BehavioralParams.mid()
        path = {s_.name: {y: top_rate_changes(s_.baseline_for(y), s_.system_for(y), calc) for y in YEARS}
                for s_ in (early, late)}
        for y in (2029, 2030, 2031):
            w = [apply_migration_response(units, p, target_year=y, baseline_cfg=s_.baseline_for(y),
                                          scenario_cfg=s_.system_for(y), calculator=calc,
                                          top_rate_path=path[s_.name])["weight"] for s_ in (early, late)]
            np.testing.assert_array_equal(w[0], w[1])
        # and in 2029 it is year one: 0.10 x 2 points x 1/5
        out = apply_migration_response(units, p, target_year=2029, baseline_cfg=late.baseline_for(2029),
                                       scenario_cfg=late.system_for(2029), calculator=calc,
                                       top_rate_path=path[late.name])
        assert out["_migration_factor"].min() == pytest.approx(1 - p.migration_elast * 2 * 0.2)

    def test_a_later_increase_phases_in_from_its_own_year(self, calc):
        path = {2027: {"single": (1.0, 500_000, 500_000)}, 2028: {"single": (1.0, 500_000, 500_000)},
                2029: {"single": (3.0, 500_000, 500_000)}}
        from tax_modeler.scenarios.behavioral_response import _phased_rate_change
        # 1 point in its third year (3/5) plus 2 more in their first (1/5)
        assert _phased_rate_change(path, "single", 2029, 5) == pytest.approx(1 * 0.6 + 2 * 0.2)
        # a constant change is change x phase: the constant form
        assert _phased_rate_change({2027: {"single": (2.0, 0, 0)}}, "single", 2029, 5) == pytest.approx(2 * 0.6)

    def test_migration_never_takes_more_than_everyone(self, calc):
        vint = [{"from": v["from"], "brackets": {fs: rows[:-1] + [[rows[-1][0], 40.0]]
                                                  for fs, rows in v["brackets"].items()}}
                for v in current_law_vintages(calc)]
        s_ = spec(income_tax={"bracket_vintages": vint})
        units = _units(3_000, seed=9, top=True)
        # an elasticity large enough to take more than everyone (the value
        # used before September 27, 2026)
        strong = dataclasses.replace(BehavioralParams.high(), migration_elast=0.15)
        out = apply_migration_response(units, strong, target_year=2031,
                                       baseline_cfg=s_.baseline_for(2031), scenario_cfg=s_.system_for(2031),
                                       calculator=calc, bill_effective_year=2027)
        assert (out["weight"] >= 0).all()
        assert (out.loc[units["income"] >= 1_000_000, "weight"] == 0).all()

    def test_half_tier_starts_at_current_laws_top_floor(self, calc):
        flat = {fs: [[0, 14.0]] for fs in ("single", "head_of_household", "married_filing_jointly")}
        s_ = spec(income_tax={"brackets": flat})
        units = _units(4_000, seed=10, top=True)
        out = apply_migration_response(units, BehavioralParams.mid(), target_year=2027,
                                       baseline_cfg=s_.baseline_for(2027), scenario_cfg=s_.system_for(2027),
                                       calculator=calc)
        moved = out["weight"].to_numpy() != units["weight"].to_numpy()
        floors = units["filing_status"].map({"single": 500_000, "married_filing_separately": 500_000,
                                             "head_of_household": 750_000,
                                             "married_filing_jointly": 1_000_000}).to_numpy()
        np.testing.assert_array_equal(moved, units["income"].to_numpy() >= floors)

    def test_pte_needs_a_top_rate_increase(self, calc):
        units = _units(3_000, seed=4, top=True)
        p = dataclasses.replace(BehavioralParams.mid(), pte_capture=0.35)
        cut = spec(income_tax={"brackets": {"single": [[0, 1.4], [500_000, 12.0]],
                                            "head_of_household": {"scale": "single", "factor": 1.5},
                                            "married_filing_jointly": {"scale": "single", "factor": 2}}})
        sd = spec(income_tax={"standard_deduction": {"single": 20_000, "head_of_household": 30_000,
                                                     "married_filing_jointly": 40_000}})
        for s_ in (cut, sd):
            out = estimate_pte_election_shift_M(units, p, baseline_cfg=s_.baseline_for(2027),
                                                scenario_cfg=s_.system_for(2027), calculator=calc)
            assert out["pte_revenue_loss_$M"] == 0


# ---------------------------------------------------------------------------
# presets and scenarios
# ---------------------------------------------------------------------------

class TestPresets:

    @pytest.mark.parametrize("d", presets(), ids=lambda d: d["name"])
    def test_valid(self, d):
        IncomeTaxSpec.from_dict(d)

    def test_act46_preset_is_act46(self, calc):
        s = IncomeTaxSpec.from_dict(next(d for d in presets(calc) if d["name"] == "act46"))
        for y in YEARS:
            # system_to_json takes statutory systems only; the registry's keep
            # the stacked capital-gains shortcut for the published runs.
            a, b = system_to_json(s.system_for(y), calc), system_to_json(
                dataclasses.replace(TaxSystemRegistry.get_act46_system(y), cg_alt_tax="statute"), calc)
            assert a["brackets"] == b["brackets"] and a["standard_deduction"] == b["standard_deduction"]

    @pytest.mark.parametrize("name, rate", [("cg_9", 9.0), ("cg_ordinary", None)])
    def test_capital_gains_presets(self, calc, name, rate):
        d = next(d for d in presets(calc) if d["name"] == name)
        s = IncomeTaxSpec.from_dict(d)
        assert load_spec(REPO / f"reforms/examples/{name}.yaml") == s
        for y in YEARS:
            cfg = s.system_for(y)
            assert cfg.capital_gains_rate_pct == rate
            a, b = system_to_json(cfg, calc), system_to_json(current_law_system(y), calc)
            assert a["brackets"] == b["brackets"] and a["standard_deduction"] == b["standard_deduction"]

    def test_top_rate_14_changes_only_the_top_rate(self, calc):
        s = IncomeTaxSpec.from_dict(next(d for d in presets(calc) if d["name"] == "top_rate_14"))
        for y in YEARS:
            a, b = system_to_json(s.system_for(y), calc), system_to_json(current_law_system(y), calc)
            for fs in a["brackets"]:
                assert a["brackets"][fs][:-1] == b["brackets"][fs][:-1]
                assert a["brackets"][fs][-1] == [b["brackets"][fs][-1][0], 14.0]


def test_realization_response_by_scenario():
    # the LOW revenue scenario has the strong response, as with ETI and migration
    assert {k: s.behavioral_params.cg_beta for k, s in SCENARIOS.items()} == {
        "low": 2.6, "mid": 2.0, "high": 1.6}
    assert BehavioralParams.static().cg_beta == 0


def test_scenarios_match_the_act24_run():
    spec_ = importlib.util.spec_from_file_location("enh", REPO / "chain/forecast_sb3125_enhanced.py")
    mod = importlib.util.module_from_spec(spec_)
    sys.modules["enh"] = mod
    spec_.loader.exec_module(mod)
    by_label = {s["label"]: s for s in mod.SCENARIOS}
    for key, sc in SCENARIOS.items():
        e = by_label[sc.label]
        assert (sc.alpha, sc.top_premium, sc.behavior, sc.growth_z) == (
            e["alpha"], e["top_premium"], e["behav"], e.get("growth_z", 0.0)), key
        assert e["macro_shock"] is None


# ---------------------------------------------------------------------------
# population, scoring, web files (synthetic population)
# ---------------------------------------------------------------------------

# A fixed capital-gains anchor for the synthetic population (the real one is
# computed by tax_modeler.simulator.gains.ensure_gains_anchor): class codes
# cycle through the six classes that carry gains. The $400K+ scale factors
# differ by scenario, which the real anchor's do not (LOW and HIGH keep MID's
# factors; test_low_and_high_keep_mids_factors), so these tests catch a reader
# that takes another scenario's factors.
SYNTH_K = {"low": [0.0, 0.9, 1.5, 1.4, 2.4, 1.95, 1.0],
           "mid": [0.0, 0.9, 1.5, 1.4, 2.4, 2.0, 0.85],
           "high": [0.0, 0.9, 1.5, 1.4, 2.4, 2.05, 0.75]}


def _synthetic_population(n=120, years=(2027, 2028), anchor=True) -> Population:
    rng = np.random.default_rng(9)
    care_rng = np.random.default_rng(10)         # its own stream: the draws below stay as they were
    hh = np.repeat(np.arange(n // 2), 2)
    a = {
        "filer_id": np.array([f"U{i}" for i in range(n)]),
        "hh_id": np.array([f"H{i}" for i in range(n // 2)]),
        "hh": hh.astype(np.int32),
        "fs": rng.integers(0, 4, n).astype(np.uint8),
        "deps": rng.integers(0, 3, n).astype(np.uint8),
        "weight": rng.uniform(1, 30, n),
        "cg": np.where(rng.random(n) < 0.2, 0.4, 0.0),
        "hh_weight": rng.uniform(5, 40, n // 2),
        "care_n": care_rng.integers(0, 3, n).astype(np.uint8),
        # renters-credit exemptions (0: not a renter paying over $1,000); its own stream, so the draws above stay put
        "rent_ex": np.random.default_rng(7).integers(0, 4, n).astype(np.uint8),
        "filers_65": np.random.default_rng(8).integers(0, 2, n).astype(np.uint8),
    }
    for y in years:
        a[f"care_earn_{y}"] = care_rng.uniform(0, 80_000, n)
        a[f"care_exp_{y}"] = hi_cdcc.expected_capped_expense(a["care_n"], a[f"care_earn_{y}"], hi_cdcc.caps_for_year(y))
        a[f"agi_{y}"] = rng.lognormal(11, 1.3, n)
        a[f"item_{y}"] = a[f"agi_{y}"] * 0.1
        a[f"tci_{y}"] = a[f"agi_{y}"] * 1.05
        a[f"order_{y}"] = rng.permutation(n).astype(np.int32)
        a[f"quint_{y}"] = rng.integers(0, 5, n // 2).astype(np.uint8)
        for k in ("low", "high"):
            idx = np.array([0, 5], dtype=np.int32)
            a[f"ovr_{k}_{y}_idx"] = idx
            a[f"ovr_{k}_{y}_agi"] = a[f"agi_{y}"][idx] * 1.1
            a[f"ovr_{k}_{y}_item"] = a[f"item_{y}"][idx]
            care = np.flatnonzero(a["care_n"])[:2].astype(np.int32)      # families whose earnings limit moved
            a[f"care_{k}_{y}_idx"] = care
            a[f"care_{k}_{y}_earn"] = np.array([500.0, 700.0])
            a[f"care_{k}_{y}_exp"] = hi_cdcc.expected_capped_expense(
                a["care_n"][care], a[f"care_{k}_{y}_earn"], hi_cdcc.caps_for_year(y))
    for k in ("low", "high"):
        a[f"tail_{k}_idx"] = np.array([7], dtype=np.int32)
        a[f"tail_{k}_weight"] = np.array([2.0])
        a[f"tail_{k}_cg"] = np.array([0.5])
    meta = {"years": list(years), "filing_statuses": ["single", "married_filing_jointly",
                                                      "head_of_household", "married_filing_separately"],
            "quintile_labels": ["Q1 (bottom 20%)", "Q2", "Q3", "Q4", "Q5 (top 20%)"],
            "quintile_breaks": [20_000, 45_000, 80_000, 140_000], "n_units": n,
            "n_households": n // 2, "scenarios": {}, "calibrated_base": {}}
    if anchor:
        for y in years:
            a[f"cgcls_{y}"] = np.where(a["cg"] > 0, 1 + np.arange(n) % 6, 0).astype(np.uint8)
            for k in ("low", "high"):
                a[f"cgcls_{k}_{y}_idx"] = np.array([7], dtype=np.int32)   # the tail unit: $1M+
                a[f"cgcls_{k}_{y}_val"] = np.array([6], dtype=np.uint8)
        meta["cg_anchor"] = {"top_share": TOP_SHARE_1M, "classes": list(CLASSES),
                             "k": {s: {str(y): SYNTH_K[s] for y in years} for s in SYNTH_K},
                             "rows": {}}
    return Population(arrays=a, meta=meta)


def _score_option(page, sc, income, nltcg, cap_new, *, behavioral: bool):
    """forecast_cg_rate_options.score_option at 65e1a6e, verbatim (the unused
    ``yr`` argument dropped; BETA and CAP_CURRENT from ``page``)."""
    base_tax = sc.tax(income, nltcg, page.CAP_CURRENT)
    if not behavioral:
        return sc.tax(income, nltcg, cap_new) - base_tax
    mr = sc.marginal_rate(income)
    state0 = np.minimum(mr, page.CAP_CURRENT)
    state1 = mr if cap_new is None else np.minimum(mr, cap_new)
    d_tau = np.maximum(0.0, state1 - state0)
    kept = nltcg * np.exp(-page.BETA * d_tau)
    income1 = income - (nltcg - kept)
    return sc.tax(income1, kept, cap_new) - base_tax


class TestPopulationScoring:

    def test_overrides_apply(self):
        pop = _synthetic_population()
        mid, low = unit_arrays(pop, 2027, "mid"), unit_arrays(pop, 2027, "low")
        assert low["income"][5] == pytest.approx(mid["income"][5] * 1.1)
        assert low["weight"][7] == 2.0
        # the tail's model share, and on the anchored base its class's scale
        assert unit_arrays(pop, 2027, "low", gains="model")["synthetic_cg_share"][7] == 0.5
        k = SYNTH_K["low"][6]                                    # unit 7 is in the $1M+ class: gains add to income
        assert low["synthetic_cg_share"][7] == pytest.approx(0.5 * k / (0.5 + 0.5 * k))
        assert (low["income"][[1, 2, 3]] == mid["income"][[1, 2, 3]]).all()

    def test_low_and_high_carry_their_own_care_earnings(self):
        pop = _synthetic_population()
        mid, low = (frame_for(pop, 2027, s).set_index("filer_id")["care_earned"] for s in ("mid", "low"))
        ids = pop.arrays["filer_id"][pop.arrays["care_low_2027_idx"]]
        assert low[ids].tolist() == [500.0, 700.0]
        assert (low.drop(ids) == mid.drop(ids)).all() and (mid[ids] != low[ids]).all()

    def test_anchored_share_is_the_scaled_model_share(self):
        pop = _synthetic_population()
        for s in ("low", "mid", "high"):
            before, after = unit_arrays(pop, 2028, s, gains="model"), unit_arrays(pop, 2028, s)
            model, got = before["synthetic_cg_share"], after["synthetic_cg_share"]
            cls = gains_classes(pop, 2028, s)
            k, top = np.asarray(SYNTH_K[s])[cls], cls == CLASSES.index("1mp")
            np.testing.assert_array_equal(got[~top], np.minimum(1.0, model * k)[~top])
            np.testing.assert_array_equal(after["income"][~top], before["income"][~top])
            # $1M+: the gains are scaled and the rest of income is not
            np.testing.assert_allclose((after["income"] * got)[top], (before["income"] * model * k)[top], rtol=1e-12)
            np.testing.assert_allclose((after["income"] * (1 - got))[top], (before["income"] * (1 - model))[top], rtol=1e-9)
        # a scale that would push a share past 1 stops at 1
        pop.meta["cg_anchor"]["k"]["mid"]["2028"] = [0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]
        got = unit_arrays(pop, 2028)["synthetic_cg_share"]
        top = gains_classes(pop, 2028) == CLASSES.index("1mp")   # these gains add to income, so no share passes 1
        assert got[~top].max() == 1.0 and set(np.unique(got[~top])) <= {0.0, 1.0}
        assert got[top].max() < 1.0
        with pytest.raises(ValueError, match="gains"):
            unit_arrays(pop, 2028, gains="dotax")

    def test_anchor_reproduces_anchor_nltcg(self):
        """ensure_gains_anchor on a population without one: in MID, which
        DOTAX anchors, income x share is the capital-gains page's anchored
        dollars, per unit."""
        pop = _synthetic_population(n=600, years=(2027, 2031), anchor=False)
        pop.arrays["agi_2031"][:12] = np.linspace(1.1e6, 8e6, 12)
        anchor = ensure_gains_anchor(pop)
        assert anchor["top_share"] == TOP_SHARE_1M and anchor is ensure_gains_anchor(pop)
        for y in (2027, 2031):
            d = frame_for(pop, y, "mid")
            nl, labels, rows = anchor_nltcg(frame_for(pop, y, "mid", gains="model"), y, TOP_SHARE_1M)
            g = (d["income"] * d["synthetic_cg_share"]).to_numpy()
            top = labels == "1mp"
            np.testing.assert_allclose(g[~top], nl[~top], rtol=1e-12, atol=0)
            # $1M+ gains add to income, so they are not capped at the income before them as anchor_nltcg's are
            model = frame_for(pop, y, "mid", gains="model")
            k = next(r["scale"] for r in rows if r["group"] == "1mp")
            np.testing.assert_allclose(g[top], (model["income"] * model["synthetic_cg_share"]).to_numpy()[top] * k, rtol=1e-12)
            assert (g[labels == "lt100"] == 0).all()
            assert anchor["k"]["mid"][str(y)] == [0.0] + [
                next(r["scale"] for r in rows if r["group"] == c) for c in CLASSES[1:]]
        with pytest.raises(ValueError, match="top share"):
            ensure_gains_anchor(pop, top_share=0.7)

    def test_low_and_high_keep_mids_factors(self):
        """LOW and HIGH scale their own model gains, in their own classes
        (their own income ranks), by MID's factors: their gains move with
        their top incomes rather than being pinned to DOTAX's totals."""
        pop = _synthetic_population(n=600, years=(2027, 2031), anchor=False)
        pop.arrays["agi_2031"][:12] = np.linspace(1.1e6, 8e6, 12)
        anchor = ensure_gains_anchor(pop)
        moved = pinned_differs = gains_differ = 0
        for y in (2027, 2031):
            k_mid = anchor["k"]["mid"][str(y)]
            for s in ("low", "high"):
                assert anchor["k"][s][str(y)] == k_mid
                model = frame_for(pop, y, s, gains="model")
                own_nl, labels, own_rows = anchor_nltcg(model, y, TOP_SHARE_1M)
                # the scenario's own classes, not MID's
                cls = gains_classes(pop, y, s)[pop.arrays[f"order_{y}"]]
                has = model["synthetic_cg_share"].to_numpy() > 0
                np.testing.assert_array_equal(cls[has], [CLASSES.index(x) for x in labels[has]])
                moved += int((gains_classes(pop, y, s) != gains_classes(pop, y, "mid")).sum())
                # income x share = the scenario's model gains x MID's k[class]
                d = frame_for(pop, y, s)
                g = (d["income"] * d["synthetic_cg_share"]).to_numpy()
                inc = model["income"].to_numpy()
                want = inc * model["synthetic_cg_share"].to_numpy() * np.asarray(k_mid)[[CLASSES.index(x) for x in labels]]
                want = np.where(labels == "1mp", want, np.minimum(inc, want))      # $1M+ gains add to income
                np.testing.assert_allclose(g, want, rtol=1e-12, atol=0)
                # the rule is not the old one: pinning the scenario to DOTAX
                # would have given other factors and other gains
                pinned_differs += sum(not np.isclose(r["scale"], k_mid[CLASSES.index(r["group"])])
                                      for r in own_rows)
                gains_differ += not np.allclose(g, own_nl, rtol=1e-9, atol=0)
                assert anchor["rows"][s][str(y)] == [
                    {"tax_year": y, "group": r["group"], "model_cg_M": r["model_cg_M"],
                     "anchored_cg_M": r["model_cg_M"] * k_mid[CLASSES.index(r["group"])],
                     "dotax_target_M": r["dotax_target_M"],
                     "scale": k_mid[CLASSES.index(r["group"])]} for r in own_rows]
        assert moved > 0 and pinned_differs > 0 and gains_differ > 0

    def test_frame_order(self):
        pop = _synthetic_population()
        f = frame_for(pop, 2028)
        np.testing.assert_array_equal(f["filer_id"], pop.arrays["filer_id"][pop.arrays["order_2028"]])

    def test_no_change_scores_zero(self):
        pop = _synthetic_population()
        res = score_spec(pop, spec(), distribution_years=[2027])
        for r in res["revenue"]:
            assert r["static_$M"] == 0 and r["behavioral_$M"] == 0

    def test_exemption_increase_costs_revenue(self):
        pop = _synthetic_population()
        res = score_spec(pop, spec(income_tax={"personal_exemption": 5_000}))
        assert all(r["static_$M"] < 0 for r in res["revenue"])

    def test_the_baseline_has_no_response(self, calc):
        # A 14% top rate: behavioral = the plan's tax on the population after
        # it responds minus current law's on the population as it was, so a
        # filer who moves away costs their whole tax.
        pop = _synthetic_population(years=YEARS)
        pop.arrays["agi_2029"][:20] = np.linspace(1.2e6, 9e6, 20)   # a top tail to respond
        vint = [{"from": v["from"], "brackets": {fs: rows[:-1] + [[rows[-1][0], 14.0]]
                                                  for fs, rows in v["brackets"].items()}}
                for v in current_law_vintages(calc)]
        s_ = spec(income_tax={"bracket_vintages": vint})
        r = score_spec(pop, s_, scenarios=["mid"], years=[2029])["revenue"][0]
        df = frame_for(pop, 2029, "mid")
        path = {y: top_rate_changes(s_.baseline_for(y), s_.system_for(y), calc) for y in YEARS}
        adj, _ = apply_behavioral_response(df, SCENARIOS["mid"].behavioral_params, target_year=2029,
                                           baseline_cfg=s_.baseline_for(2029),
                                           scenario_cfg=s_.system_for(2029), calculator=calc,
                                           top_rate_path=path)
        net = lambda frame, cfg: float((calc.unit_liabilities(frame, cfg)["net"]  # noqa: E731
                                        * frame["weight"].to_numpy()).sum()) / 1e6
        want = net(adj, s_.system_for(2029)) - net(df, s_.baseline_for(2029))
        assert r["behavioral_$M"] == pytest.approx(want, rel=1e-9, abs=1e-9)
        # below the pre-September 27, 2026 accounting, which scored both
        # systems on the responded population
        old = net(adj, s_.system_for(2029)) - net(adj, s_.baseline_for(2029))
        assert r["behavioral_$M"] < old

    @pytest.mark.parametrize("rate", [9.0, "ordinary"])
    def test_gains_only_plan_is_the_capital_gains_pages_method(self, calc, cg_page, rate):
        """A plan that changes only the gains rate: static and after response,
        per record, the page's score_option on the same frame and gains (MID's
        cg_beta is the page's BETA; ETI and migration do nothing)."""
        pop = _synthetic_population(n=400, years=YEARS)
        s_ = spec(income_tax={"capital_gains_rate": rate})
        assert SCENARIOS["mid"].behavioral_params.cg_beta == cg_page.BETA
        for y in (2027, 2030):
            df = frame_for(pop, y)
            base, cfg = s_.baseline_for(y), s_.system_for(y)
            adj, _ = apply_behavioral_response(df, SCENARIOS["mid"].behavioral_params, target_year=y,
                                               baseline_cfg=base, scenario_cfg=cfg, calculator=calc)
            np.testing.assert_array_equal(adj["weight"], df["weight"])       # no migration
            assert (adj["income"] < df["income"]).any()                      # gains realized less
            t0 = calc.unit_liabilities(df, base)["before_credits"]
            static = calc.unit_liabilities(df, cfg)["before_credits"] - t0
            response = calc.unit_liabilities(adj, cfg)["before_credits"] - t0
            sc = cg_page.Scorer(df, base, calc)
            income = df["income"].to_numpy()
            nltcg = income * df["synthetic_cg_share"].to_numpy()
            for ours, behavioral in ((static, False), (response, True)):
                page = _score_option(cg_page, sc, income, nltcg, cfg.cg_alt_rate, behavioral=behavioral)
                np.testing.assert_allclose(ours, page, rtol=1e-9, atol=1e-7)
            assert (response <= static + 1e-9).all() and response.sum() < static.sum()

    def test_a_gains_rate_cut_has_no_response(self):
        pop = _synthetic_population(years=YEARS)
        for r in score_spec(pop, spec(income_tax={"capital_gains_rate": 5}))["revenue"]:
            assert r["static_$M"] < 0 and r["behavioral_$M"] == r["static_$M"]

    def test_bracket_only_plans_skip_the_realization_response(self, calc, monkeypatch):
        """With the gains rate unchanged the realization step does nothing, so
        a bracket-only plan scores bitwise as without it (v1)."""
        pop = _synthetic_population(years=YEARS)
        pop.arrays["agi_2029"][:20] = np.linspace(1.2e6, 9e6, 20)
        vint = [{"from": v["from"], "brackets": {fs: rows[:-1] + [[rows[-1][0], 14.0]]
                                                  for fs, rows in v["brackets"].items()}}
                for v in current_law_vintages(calc)]
        plans = [spec(income_tax={"bracket_vintages": vint}),
                 spec(income_tax={"bracket_vintages": vint, "capital_gains_rate": 7.25})]
        with_step = [score_spec(pop, p, distribution_years=[2029]) for p in plans]
        monkeypatch.setattr(behavioral_response, "apply_realization_response",
                            lambda df, pre, params, **kw: df)
        without = [score_spec(pop, p, distribution_years=[2029]) for p in plans]
        assert with_step[0] == without[0] == with_step[1] == without[1]
        assert any(r["behavioral_$M"] != r["static_$M"] for r in with_step[0]["revenue"])

    def test_realization_leaves_the_registry_systems_alone(self, calc):
        # registry systems keep the stacked shortcut (the Act 24 pipeline wraps
        # them with act24_population.statute)
        units = _units(2_000, seed=11, top=True)
        for p in (BehavioralParams.high(), BehavioralParams.mid()):
            out = apply_realization_response(units, units, p, calculator=calc,
                                             baseline_cfg=TaxSystemRegistry.get_act46_system(2027),
                                             scenario_cfg=TaxSystemRegistry.get_sb3125_cd2_system(2027))
            pd.testing.assert_frame_equal(out, units)
        # and a statutory pair with a rise does move them
        s_ = spec(income_tax={"capital_gains_rate": 11})
        out = apply_realization_response(units, units, BehavioralParams.mid(), calculator=calc,
                                         baseline_cfg=s_.baseline_for(2027), scenario_cfg=s_.system_for(2027))
        moved = out["income"].to_numpy() != units["income"].to_numpy()
        assert moved.any() and (units["synthetic_cg_share"].to_numpy()[moved] > 0).all()
        g0 = (units["income"] * units["synthetic_cg_share"]).to_numpy()
        g1 = (out["income"] * out["synthetic_cg_share"]).to_numpy()
        np.testing.assert_allclose(out["income"] - units["income"], g1 - g0, rtol=1e-9, atol=1e-6)

    def test_migrants_from_a_temporary_rise_stay_gone(self, calc):
        # 15% in 2027-28, then current law: from 2029 the plan taxes everyone
        # as current law does, but the rise's migration unwinds only as the
        # fall phases in, and those filers' tax is lost.
        pop = _synthetic_population(years=YEARS)
        for y in YEARS:
            pop.arrays[f"agi_{y}"][:20] = np.linspace(1.2e6, 9e6, 20)
        cl = current_law_vintages(calc)
        top15 = {fs: rows[:-1] + [[rows[-1][0], 15.0]] for fs, rows in cl[0]["brackets"].items()}
        s_ = spec(income_tax={"bracket_vintages": [{"from": 2027, "brackets": top15}, cl[1]]})
        for r in score_spec(pop, s_, scenarios=["mid"])["revenue"]:
            if r["tax_year"] >= 2029:
                assert r["static_$M"] == 0
                assert r["behavioral_$M"] < 0

    def test_migration_elasticities_are_shares_per_point(self):
        # The share of $1M+ filers who leave per point of top-rate increase.
        # The US evidence is ~0.001-0.01; 0.05-0.15 (in use until September
        # 27, 2026) read percent estimates as shares.
        e = [BehavioralParams.named(k).migration_elast for k in ("low", "mid", "high")]
        assert 0 < e[0] < e[1] < e[2] <= 0.02

    def test_distribution_names_the_baseline(self):
        pop = _synthetic_population()
        d = score_spec(pop, spec(income_tax={"personal_exemption": 5_000}), distribution_years=[2027])
        cols = set(d["distribution"][2027]["quintile"][0]) | set(d["distribution"][2027]["income_class"][0])
        assert not any("act46" in c or "cd1" in c for c in cols)
        assert {"total_baseline_$M", "total_reform_$M", "avg_baseline_tax"} <= cols

    def test_distribution_totals_are_the_revenue_totals(self):
        # each unit at its own filer weight (they differ within households
        # here), so every table adds up to the static revenue
        pop = _synthetic_population()
        d = score_spec(pop, spec(income_tax={"personal_exemption": 5_000}),
                       scenarios=["mid"], distribution_years=[2027])
        rev = next(r for r in d["revenue"] if r["tax_year"] == 2027)
        for kind in ("quintile", "income_class"):
            rows = d["distribution"][2027][kind]
            for col, want in (("total_baseline_$M", rev["baseline_$M"]),
                              ("total_reform_$M", rev["reform_$M"]),
                              ("total_bracket_$M", rev["static_$M"])):
                assert sum(r[col] for r in rows) == pytest.approx(want, rel=1e-9), (kind, col)

    def test_splitting_a_bracket_changes_no_one(self, calc):
        # same rate above and below the new floor: floating-point noise only
        pop = _synthetic_population()
        vint = [{"from": v["from"], "brackets": {fs: rows + [[rows[-1][0] * 1.5, rows[-1][1]]]
                                                  for fs, rows in v["brackets"].items()}}
                for v in current_law_vintages(calc)]
        d = score_spec(pop, spec(income_tax={"bracket_vintages": vint}), distribution_years=[2027])
        for kind in ("quintile", "income_class"):
            for g in d["distribution"][2027][kind]:
                assert g["pct_pay_more"] == 0 and g["pct_pay_less"] == 0

    def test_model_version_follows_the_content(self, tmp_path):
        pop = _synthetic_population(years=YEARS)
        pop.arrays["weight"][:3] = 0.0
        pop.arrays["agi_2027"][:3] = 2_000_000          # zero-weight $1M+ records
        versions = []
        for name, src in (("a", b"k1"), ("b", b"k1"), ("c", b"k2")):
            write_web_files(pop, tmp_path / name, kernel_source=src)
            m = json.loads((tmp_path / name / "population.json").read_text())
            versions.append(m["model_version"])
        assert versions[0] == versions[1] != versions[2]
        assert m["top_tail"]["records_1m"] == int(((pop.arrays["agi_2027"] >= 1e6)
                                                   & (pop.arrays["weight"] > 0)).sum())

    def test_web_files_carry_the_gains_anchor(self, tmp_path):
        pop = _synthetic_population(years=YEARS)
        write_web_files(pop, tmp_path, kernel_source=b"k")
        m = json.loads((tmp_path / "population.json").read_text())
        assert m["web_format_version"] == WEB_FORMAT_VERSION == 8
        assert m["cg_anchor"] == {k: pop.meta["cg_anchor"][k] for k in ("top_share", "classes", "k")}
        assert {k: v["cg_beta"] for k, v in m["scenarios"].items()} == {"low": 2.6, "mid": 2.0, "high": 1.6}
        assert m["current_law"]["2027"]["capital_gains_rate"] == 7.25
        assert {"cg_9", "cg_ordinary"} <= {p["name"] for p in m["presets"]}
        blob = gzip.decompress((tmp_path / "population.bin.gz").read_bytes())
        idx = {e["name"]: e for e in m["arrays"]}
        dt = {"f8": "<f8", "u1": "u1", "u4": "<u4"}
        for name in ("cgcls_2027", "cgcls_low_2031_idx", "cgcls_high_2029_val"):
            e = idx[name]
            got = np.frombuffer(blob, dtype=dt[e["dtype"]], count=e["length"], offset=e["offset"])
            np.testing.assert_array_equal(got, pop.arrays[name])

    def test_save_load(self, tmp_path):
        pop = _synthetic_population()
        pop.save(tmp_path)
        back = Population.load(tmp_path)
        assert back.meta == pop.meta
        for k, v in pop.arrays.items():
            np.testing.assert_array_equal(back.arrays[k], v)

    def test_web_pack_round_trip(self, calc):
        _pop = _synthetic_population()
        arrays = {"x": ("f8", np.array([1.5, -2.0])), "c": ("u1", np.array([3, 4, 5])),
                  "i": ("u4", np.array([7, 70000]))}
        blob, index = pack(arrays)
        for entry in index:
            assert entry["offset"] % 8 == 0
            dt = {"f8": "<f8", "u1": "u1", "u4": "<u4"}[entry["dtype"]]
            got = np.frombuffer(blob, dtype=dt, count=entry["length"], offset=entry["offset"])
            np.testing.assert_array_equal(got, arrays[entry["name"]][1])

    def test_custom_cli(self, tmp_path, monkeypatch):
        pop = _synthetic_population(years=YEARS)
        pop.save(tmp_path / "pop")
        (tmp_path / "s.json").write_text(json.dumps(
            {"name": "cli", "first_year": 2027, "income_tax": {"personal_exemption": 3_000}}))
        monkeypatch.syspath_prepend(str(REPO))
        spec_ = importlib.util.spec_from_file_location("forecast_custom", REPO / "analyses/forecast_custom.py")
        mod = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(mod)
        out = tmp_path / "out"
        assert mod.main(["--spec", str(tmp_path / "s.json"), "--population", str(tmp_path / "pop"),
                         "--out", str(out)]) == 0
        rev = pd.read_csv(out / "revenue.csv")
        assert len(rev) == 15 and (rev["static_$M"] < 0).all()
        assert (out / "quintile_2027.csv").exists() and (out / "manifest.json").exists()
        assert mod.main(["--spec", str(tmp_path / "s.json"), "--population", str(tmp_path / "none")]) == 1
        (tmp_path / "bad.json").write_text(json.dumps({"name": "Bad", "first_year": 2027}))
        assert mod.main(["--spec", str(tmp_path / "bad.json"), "--population", str(tmp_path / "pop")]) == 2
        # a missing file, broken YAML, a year the population lacks: messages, not tracebacks
        (tmp_path / "broken.yaml").write_text("first_year: [2027\n")
        for argv in (["--spec", str(tmp_path / "missing.yaml")],
                     ["--spec", str(tmp_path / "broken.yaml")],
                     ["--spec", str(tmp_path / "s.json"), "--distribution-year", "2026"]):
            assert mod.main(argv + ["--population", str(tmp_path / "pop"), "--out", str(tmp_path / "x")]) == 2

    def test_custom_cli_without_mid(self, tmp_path, monkeypatch, capsys):
        pop = _synthetic_population(years=YEARS)
        pop.save(tmp_path / "pop")
        (tmp_path / "s.json").write_text(json.dumps({"name": "lo", "first_year": 2027, "behavior": ["low"],
                                                     "income_tax": {"personal_exemption": 3_000}}))
        monkeypatch.syspath_prepend(str(REPO))
        spec_ = importlib.util.spec_from_file_location("forecast_custom", REPO / "analyses/forecast_custom.py")
        mod = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(mod)
        assert mod.main(["--spec", str(tmp_path / "s.json"), "--population", str(tmp_path / "pop"),
                         "--out", str(tmp_path / "out")]) == 0
        printed = capsys.readouterr().out
        assert "MID static" not in printed and "nan" not in printed.lower()


# ---------------------------------------------------------------------------
# credits: the state EITC and the food/excise credit
# ---------------------------------------------------------------------------

def _wfc_run(directory: Path) -> Path:
    """A small working-family credits run: the EITC at 40% is twice 20%."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, y in enumerate(YEARS):
        rows.append({"tax_year": y, "eitc_expanded_$M": 2 * (40.0 + i), "eitc_reverted_$M": 40.0 + i,
                     "food_expanded_$M": 55.0 - i, "food_reverted_$M": 20.0 - i / 2})
    pd.DataFrame(rows).to_csv(directory / "revenue_by_year.csv", index=False)
    (directory / "manifest.json").write_text(json.dumps({
        "created_at": "2026-10-09T00:00:00+00:00", "git_sha": "abc1234", "params_fingerprint": "f",
        "params": {"eitc_rates": [0.4, 0.2], "takeup_eitc": 0.98, "takeup_food": 0.75}}))
    return directory


class TestCredits:

    @pytest.fixture
    def table(self, tmp_path):
        from tax_modeler.simulator.credits import load_credit_table
        return load_credit_table(_wfc_run(tmp_path / "wfc"), YEARS)

    @pytest.mark.parametrize("credits, eitc, food", [
        ({}, None, None),
        ({"eitc_percent": 40}, 40.0, None),
        ({"eitc_percent": 0, "food_excise": "pre_act163"}, 0.0, "pre_act163"),
        ({"eitc_percent": "current_law", "food_excise": "act163"}, None, "act163"),
        ({"food_excise": "current_law"}, None, None),
    ])
    def test_parse_and_round_trip(self, credits, eitc, food):
        s = spec(credits=credits)
        assert (s.eitc_percent, s.food_excise) == (eitc, food)
        assert s.changes_credits == (eitc is not None or food is not None)
        assert not s.changes_anything          # the income tax is unchanged
        assert IncomeTaxSpec.from_dict(s.to_dict()) == s
        assert ("credits" in s.to_dict()) == s.changes_credits

    def test_invalid_credits_are_in_the_kernel_lists(self):
        from tax_modeler.simulator.golden import invalid_credit_specs
        assert all(d in invalid_specs() for d in invalid_credit_specs())
        for d in invalid_credit_specs():
            with pytest.raises(ConfigError, match=r"credits"):
                IncomeTaxSpec.from_dict(d)

    def test_current_law(self):
        from tax_modeler.simulator.credits import current_law_eitc_percent, current_law_food_excise
        assert [current_law_eitc_percent(y) for y in (2027, 2028)] == [40.0, 20.0]
        assert [current_law_food_excise(y) for y in (2027, 2028)] == ["act163", "pre_act163"]

    def test_costs(self, table):
        from tax_modeler.simulator.credits import credit_changes
        assert table["eitc_per_point_$M"]["2028"] == pytest.approx(41.0 / 20)
        # current law, spelled out, costs nothing
        assert all(r["total_$M"] == 0 for r in credit_changes(None, None, 2027, table))
        renew = {r["tax_year"]: r for r in credit_changes(40.0, "act163", 2027, table)}
        assert renew[2027]["total_$M"] == 0                       # Act 163 is still law in 2027
        assert renew[2028]["eitc_$M"] == pytest.approx(-41.0)     # 40% - 20% = the 20% credit again
        assert renew[2028]["food_excise_$M"] == pytest.approx(-(54.0 - 19.5))
        assert renew[2029]["total_$M"] == pytest.approx(renew[2029]["eitc_$M"] + renew[2029]["food_excise_$M"])
        # the EITC is linear in its share; nothing before the first year
        half = {r["tax_year"]: r for r in credit_changes(30.0, None, 2030, table)}
        assert half[2029]["total_$M"] == 0 and half[2030]["eitc_$M"] == pytest.approx(-43.0 / 2)
        # the earlier food/excise table in 2027 raises revenue
        early = credit_changes(None, "pre_act163", 2027, table)
        assert early[0]["food_excise_$M"] == pytest.approx(55.0 - 20.0) and early[1]["total_$M"] == 0

    def test_federal_eitc_parameters(self, table):
        from tax_modeler.credits.eitc import eitc_parameters_for_year
        for y in YEARS:
            p, got = eitc_parameters_for_year(y, extrapolate=True), table["federal_eitc"][str(y)]
            assert got["investment_income_limit"] == p.investment_income_limit
            assert [c["max_credit"] for c in got["by_children"]] == [p.by_children[n].max_credit for n in range(4)]

    def test_table_checks(self, tmp_path):
        from tax_modeler.simulator.credits import load_credit_table
        d = _wfc_run(tmp_path / "wfc")
        with pytest.raises(ValueError, match="no tax years"):
            load_credit_table(d, (2027, 2032))
        df = pd.read_csv(d / "revenue_by_year.csv")
        df.loc[0, "eitc_expanded_$M"] += 1
        df.to_csv(d / "revenue_by_year.csv", index=False)
        with pytest.raises(ValueError, match="twice"):
            load_credit_table(d, YEARS)

    def test_score_spec_needs_the_table(self, table):
        pop = _synthetic_population(years=YEARS)
        s = spec(credits={"eitc_percent": 40})
        with pytest.raises(ValueError, match="credit_table"):
            score_spec(pop, s)
        res = score_spec(pop, s, credit_table=table)
        assert all(r["static_$M"] == 0 for r in res["revenue"])   # income tax untouched
        assert [r["tax_year"] for r in res["credits"]] == list(YEARS)

    def test_web_meta_carries_the_table(self, tmp_path, table):
        pop = _synthetic_population(years=YEARS)
        write_web_files(pop, tmp_path / "a", kernel_source=b"k", credits=table)
        write_web_files(pop, tmp_path / "b", kernel_source=b"k")
        a, b = (json.loads((tmp_path / n / "population.json").read_text()) for n in "ab")
        assert a["credits"] == table and b["credits"] is None
        assert a["model_version"] != b["model_version"]     # a new credit table changes the version

    def test_an_identical_rebuild_keeps_the_version(self, tmp_path, table):
        """A rerun stamps a new created_at and git_sha on the calibrated base
        and the credit table without changing a result; the content hash, which
        the page compares, stays."""
        import copy
        versions = []
        for name, stamp in (("a", ("2026-10-09T09:34:13+00:00", "493ef76")),
                            ("b", ("2026-10-28T03:14:03+00:00", "f66c329"))):
            pop = _synthetic_population(years=YEARS)
            pop.meta["calibrated_base"] = {"created_at": stamp[0], "git_sha": stamp[1],
                                           "params_fingerprint": "ab6b63a25f3fa23b"}
            t = copy.deepcopy(table)
            t["source"].update(created_at=stamp[0], git_sha=stamp[1])
            write_web_files(pop, tmp_path / name, kernel_source=b"k", credits=t)
            versions.append(json.loads((tmp_path / name / "population.json").read_text())["model_version"])
        (date_a, hash_a), (date_b, hash_b) = (v.split("+") for v in versions)
        assert hash_a == hash_b and (date_a, date_b) == ("2026-10-09", "2026-10-28")
        pop.meta["calibrated_base"]["params_fingerprint"] = "different"   # not a stamp
        write_web_files(pop, tmp_path / "c", kernel_source=b"k", credits=t)
        c = json.loads((tmp_path / "c" / "population.json").read_text())["model_version"]
        assert c.split("+")[1] != hash_b

    def test_preset_and_example(self, table):
        d = next(d for d in presets() if d["name"] == "renew_act163")
        s = IncomeTaxSpec.from_dict(d)
        assert load_spec(REPO / "reforms/examples/renew_act163.yaml") == s
        assert (s.first_year, s.eitc_percent, s.food_excise, s.changes_anything) == (2028, 40.0, "act163", False)

    def test_custom_cli(self, tmp_path, monkeypatch, capsys, table):
        pop = _synthetic_population(years=YEARS)
        pop.save(tmp_path / "pop")
        (tmp_path / "s.json").write_text(json.dumps({"name": "cr", "first_year": 2028,
                                                     "credits": {"eitc_percent": 40, "food_excise": "act163"}}))
        monkeypatch.syspath_prepend(str(REPO))
        spec_ = importlib.util.spec_from_file_location("forecast_custom", REPO / "analyses/forecast_custom.py")
        mod = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(mod)
        argv = ["--spec", str(tmp_path / "s.json"), "--population", str(tmp_path / "pop"),
                "--out", str(tmp_path / "out")]
        assert mod.main(argv) == 1                       # no credits.json next to the population
        (tmp_path / "pop" / "credits.json").write_text(json.dumps(table))
        assert mod.main(argv) == 0
        cred = pd.read_csv(tmp_path / "out" / "credits.csv")
        assert cred.loc[cred.tax_year == 2028, "eitc_$M"].item() == pytest.approx(-41.0)
        assert "Credits (EITC + food/excise)" in capsys.readouterr().out
