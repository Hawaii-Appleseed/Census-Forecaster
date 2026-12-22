"""Score many reforms on the simulator population.

No tax arithmetic here: every score is ``score_with_response``, the function ``simulator.score`` and the Act 24 page use.
What a search saves is the work that does not depend on the policy: each (year, scenario) frame is built, and its columns
read for the Rust kernel, once.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import numpy as np

from tax_modeler.config.tax_system_config import TaxCalculator
from tax_modeler.liability import rust_taxcalc
from tax_modeler.reform.income_tax_spec import IncomeTaxSpec, current_law_system
from tax_modeler.scenarios.behavioral_response import (
    BehavioralParams,
    score_with_response,
    top_rate_path,
)
from tax_modeler.simulator.credits import spec_credit_changes
from tax_modeler.simulator.gains import ensure_gains_anchor
from tax_modeler.simulator.population import Population, frame_for
from tax_modeler.simulator.scenarios import SCENARIOS


@dataclasses.dataclass(frozen=True)
class YearScore:
    """One tax year's change against current law, $M. ``credits``: the credits' part (negative = the state pays more)."""

    static: float
    behavioral: float
    credits: float

    def net(self, *, response: bool = True) -> float:
        return (self.behavioral if response else self.static) + self.credits


class Scorer:
    """Reform scores against current law (Act 24) on ``pop``, residents only, as the simulator page reports them.

    ``gains_level``: scale on every filer's long-term gains (1.0: DOTAX TY2023 grown with CBO). Income moves with them,
    dollar for dollar, in the baseline and the reform alike. The capital gains page's levels
    (``cg_anchor.anchor_nltcg(level=)``) hold income fixed instead, which turns missing gains into ordinary income: harmless
    for a gains rate, but it would make a top-rate increase look better in a poor year for gains.
    """

    def __init__(self, pop: Population, credit_table: dict | None = None, *, gains_level: float = 1.0):
        self.credit_table = credit_table
        self.calc = TaxCalculator()
        self.count = 0
        ensure_gains_anchor(pop)
        self.pop = pop
        self.gains_level = gains_level
        self._frames: dict = {}
        self._law = {y: current_law_system(y) for y in pop.years}

    def _frame(self, year: int, scenario: str):
        key = (year, scenario)
        if key not in self._frames:
            df = frame_for(self.pop, year, scenario)
            if self.gains_level != 1.0:
                income = df["income"].to_numpy(float)
                gains = income * df["synthetic_cg_share"].to_numpy(float)
                moved = income + gains * (self.gains_level - 1.0)
                share = np.divide(gains * self.gains_level, moved, out=np.zeros_like(moved), where=moved != 0)
                df = df.assign(income=moved, hi_agi=moved, synthetic_cg_share=share)
            self._frames[key] = (df, rust_taxcalc.extract_if_enabled(df))
        return self._frames[key]

    def score(self, spec: IncomeTaxSpec, years: Iterable[int], *, scenario: str = "mid",
              params: BehavioralParams | None = None) -> dict[int, YearScore]:
        """``params``: a response other than the scenario's own."""
        years = tuple(years)
        params = params or SCENARIOS[scenario].behavioral_params
        self.count += 1
        credits = dict.fromkeys(years, 0.0)
        if spec.changes_credits:
            if self.credit_table is None:
                raise ValueError(f"spec {spec.name!r} changes credits; the scorer needs a credit_table")
            credits.update({r["tax_year"]: r["total_$M"] for r in spec_credit_changes(spec, self.credit_table)})
        if not spec.changes_anything:
            return {y: YearScore(0.0, 0.0, credits[y]) for y in years}
        systems = {y: spec.system_for(y) for y in self.pop.years}
        path = top_rate_path(self._law.__getitem__, systems.__getitem__, self.pop.years, self.calc)
        out = {}
        for y in years:
            df, arrays = self._frame(y, scenario)
            rev, _, _ = score_with_response(df, params, target_year=y, baseline_cfg=self._law[y], scenario_cfg=systems[y],
                                            calculator=self.calc, top_rate_path=path, arrays=arrays)
            out[y] = YearScore(rev["static_$M"], rev["behavioral_$M"], credits[y])
        return out

    def distribution(self, spec: IncomeTaxSpec, year: int) -> list[dict]:
        """MID, static: each fifth's income tax change (``simulator.score``'s table; credits are not in it)."""
        from tax_modeler.simulator.score import score_systems

        res = score_systems(self.pop, spec.baseline_for, spec.system_for, years=(year,), scenarios=(),
                            distribution_years=(year,), calculator=self.calc)
        return res["distribution"][year]["quintile"]
