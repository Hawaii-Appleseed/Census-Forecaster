//! The tax arithmetic of `TaxCalculator.unit_liabilities` (`tax_modeler.config.tax_system_config`): the bracket tax
//! with the HRS §235-51(f) capital-gains alternative tax (the stacked shortcut and the statute), deductions,
//! exemptions, and `HawaiiTaxCredits.total_credits_arrays` (food/excise, renters, care, renewable energy).
//!
//! No pyo3, numpy or rayon: plain slices and structs in, `Vec` out, so this file also compiles to WebAssembly
//! (`wasm32-unknown-unknown`). The PyO3 wrapper in `taxcalc.rs` parses and calls it. The public interface is
//! additive: other crates include this file with `#[path]`.
//!
//! Parity with Python is bit for bit, so every operation keeps Python's order and its NaN rules. The Python side
//! extracts the frame's columns once (`tax_modeler.rust_taxcalc`) and resolves the system (schedules, deductions,
//! credit tables) into plain numbers; this module only does arithmetic, and holds no statute constants except the
//! ones the Python code itself spells inline (the renewable-energy amounts, the HB 2306 / SB 3125 care schedules).
//!
//! Rows the Python array path hands to the scalar credit method (non-finite income or tax) are returned as
//! `slow`; the glue runs that method on them, so they cannot differ.

// numpy's elementwise maximum / minimum: NaN if either is NaN, else the larger / smaller. For equal values the
// zero of the preferred sign wins on arm64 (+0 for maximum, -0 for minimum); x86 numpy picks by operand order,
// so the sign of a zero result is the one thing not pinned across CPUs (the value is).
#[inline]
pub fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a == 0.0 {
        if a.is_sign_positive() { a } else { b }
    } else {
        a
    }
}

#[inline]
pub fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a == 0.0 {
        if a.is_sign_negative() { a } else { b }
    } else {
        a
    }
}

/// `np.searchsorted(v, x, side="right")`: NaN sorts after everything.
#[inline]
pub fn ss_right(v: &[f64], x: f64) -> usize {
    if x.is_nan() {
        v.len()
    } else {
        v.partition_point(|&f| f <= x)
    }
}

/// `np.searchsorted(v, x, side="left")`.
#[inline]
pub fn ss_left(v: &[f64], x: f64) -> usize {
    if x.is_nan() {
        v.len()
    } else {
        v.partition_point(|&f| f < x)
    }
}

pub struct Status {
    pub floors: Vec<f64>,
    pub rates: Vec<f64>,
    pub cum: Vec<f64>,
    pub sd: f64,
    pub joint_table: bool,
    pub mfj: bool,
    pub cap_floor: f64,
}

impl Status {
    /// `liability.cg_alternative.cap_floor`: the floor of the first bracket whose rate reaches `cap`.
    pub fn cap_floor(floors: &[f64], rates: &[f64], cap: Option<f64>) -> f64 {
        match cap {
            Some(c) => match rates.iter().position(|&r| r >= c - 1e-12) {
                Some(i) => floors[i],
                None => f64::INFINITY,
            },
            None => f64::INFINITY,
        }
    }

    /// `cum[idx] + (ti - floors[idx]) * rates[idx]` (`TaxCalculator._vectorized_bracket_tax`).
    #[inline]
    pub fn bracket(&self, ti: f64) -> f64 {
        let last = self.floors.len() as isize - 1;
        let idx = (ss_right(&self.floors, ti) as isize - 1).clamp(0, last) as usize;
        self.cum[idx] + (ti - self.floors[idx]) * self.rates[idx]
    }
}

pub struct FoodTable {
    pub ceilings: Vec<f64>,
    pub amounts: Vec<f64>, // one longer than ceilings: 0 at or above the last
}

pub struct Care {
    pub scenario: Scenario,
    pub cap0: f64,
    pub cap1: f64,
    pub pct_ceilings: Vec<f64>,
    pub pct_values: Vec<f64>, // one longer than ceilings
    pub pay_edges: Vec<f64>,
    pub pay_rates: Vec<f64>,
    pub donors1: (Vec<f64>, Vec<f64>),
    pub donors2: (Vec<f64>, Vec<f64>),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Scenario {
    Current,
    Hb2306,
    Sb3125,
}

pub struct Renters {
    pub per_exemption: f64,
    pub income_limit: f64,
    pub takeup: f64,
}

/// Everything a unit's tax depends on besides its own columns.
pub struct System {
    pub personal_exemption: f64,
    pub statute: bool,
    pub cap: Option<f64>,
    pub stacked_rate: f64,
    pub statuses: Vec<Status>,
    pub food_single: FoodTable,
    pub food_joint: FoodTable,
    pub food_amount_pct: f64,
    pub care: Care,
    pub renters: Renters,
}

/// The statutory alternative tax on one unit (`liability.cg_alternative.alternative_tax`).
#[inline]
pub fn alternative_tax(s: &Status, ti: f64, gains: f64, cap: Option<f64>) -> f64 {
    let regular = s.bracket(ti);
    let Some(cap) = cap else { return regular };
    let ncg = np_min(np_max(gains, 0.0), ti); // np.clip(gains, 0.0, ti)
    let base = np_max(ti - ncg, np_min(ti, s.cap_floor));
    let alt = s.bracket(base) + cap * (ti - base);
    np_min(regular, alt)
}

impl Care {
    #[inline]
    fn percent(&self, agi: f64) -> f64 {
        match self.scenario {
            Scenario::Hb2306 => {
                if agi <= 80_000.0 {
                    0.50
                } else if agi <= 90_000.0 {
                    0.45
                } else if agi <= 100_000.0 {
                    0.40
                } else if agi <= 110_000.0 {
                    0.35
                } else if agi <= 120_000.0 {
                    0.30
                } else if agi <= 130_000.0 {
                    0.25
                } else if agi <= 140_000.0 {
                    0.20
                } else if agi <= 150_000.0 {
                    0.15
                } else if agi <= 160_000.0 {
                    0.10
                } else {
                    0.05
                }
            }
            Scenario::Sb3125 => {
                // py_max(0, agi - 43_000): the second argument only where it is strictly greater
                let x = agi - 43_000.0;
                let m = if x > 0.0 { x } else { 0.0 };
                let steps = (m / 3_000.0).ceil();
                let b = 0.35 - 0.01 * steps;
                if b > 0.15 { b } else { 0.15 } // py_max(0.15, b)
            }
            Scenario::Current => self.pct_values[ss_left(&self.pct_ceilings, agi)],
        }
    }

    /// `hi_cdcc.expected_capped_expense` for one unit.
    #[inline]
    fn expenses(&self, children: f64, earned: f64, agi: f64) -> f64 {
        // pay_probability: NaN income counts as 0
        let a = if agi.is_nan() { 0.0 } else { agi };
        let pay = self.pay_rates[ss_right(&self.pay_edges, a)];
        let earn = np_max(earned, 0.0);
        // the bills' schedules carry their own $10k / $20k limits (total_credits_arrays), whatever the year's law says
        let (cap0, cap1) = if self.scenario == Scenario::Current { (self.cap0, self.cap1) } else { (10_000.0, 20_000.0) };
        let cap = if children >= 2.0 { cap1 } else { cap0 };
        let donors = if children >= 2.0 {
            Some(&self.donors2)
        } else if children == 1.0 {
            Some(&self.donors1)
        } else {
            None
        };
        let mut out = 0.0f64;
        if let Some((x, p)) = donors {
            for (xj, pj) in x.iter().zip(p.iter()) {
                out += pj * np_min(np_min(*xj, cap), earn);
            }
        }
        pay * out
    }
}

/// The per-unit columns `unit_liabilities` reads. Optional columns are `None` when the frame lacks them.
pub struct Units<'a> {
    pub incomes: &'a [f64],
    pub status: &'a [i64],
    pub deps: &'a [i64],
    pub nan_dep: &'a [bool],
    pub nan_exemp: &'a [bool],
    pub num_exemptions: &'a [f64],
    pub itemized: Option<&'a [f64]>,
    pub cg_share: &'a [f64],
    pub care_children: Option<&'a [f64]>,
    pub care_earned: Option<&'a [f64]>,
    pub renter_ex: &'a [f64],
}

/// Per-unit liabilities and credits. `credits` and `child_care` are 0 on rows the credit calculation skips (NaN
/// exemptions or dependents) and on the `slow` rows (indices of units with a non-finite income or tax).
pub struct Liabilities {
    pub before_credits: Vec<f64>,
    pub credits: Vec<f64>,
    pub child_care: Vec<f64>,
    pub slow: Vec<i64>,
}

pub fn unit_liabilities(u: &Units, sys: &System) -> Result<Liabilities, String> {
    let (inc, st, dp, nd, ne) = (u.incomes, u.status, u.deps, u.nan_dep, u.nan_exemp);
    let (nex, share, rex) = (u.num_exemptions, u.cg_share, u.renter_ex);
    let (item, cch, cer) = (u.itemized, u.care_children, u.care_earned);
    let n = inc.len();
    for len in [st.len(), dp.len(), nd.len(), ne.len(), nex.len(), share.len(), rex.len()] {
        if len != n {
            return Err("column lengths differ".into());
        }
    }
    for o in [item, cch, cer].into_iter().flatten() {
        if o.len() != n {
            return Err("column lengths differ".into());
        }
    }
    if let Some(&bad) = st.iter().find(|&&c| c < 0 || c as usize >= sys.statuses.len()) {
        return Err(format!("status code {bad} has no schedule"));
    }

    let mut liab = vec![0.0f64; n];
    let mut credits = vec![0.0f64; n];
    let mut child_care = vec![0.0f64; n];
    let mut slow: Vec<i64> = Vec::new();

    for i in 0..n {
        let s = &sys.statuses[st[i] as usize];
        let income = inc[i];
        // deductions: max(standard, itemized); exemptions; taxable income on the full AGI
        let ded = match item {
            Some(v) => np_max(s.sd, v[i]),
            None => s.sd,
        };
        let exemption_amount = nex[i] * sys.personal_exemption;
        let taxable_full = np_max(0.0, income - ded - exemption_amount);
        let cg_income = np_max(0.0, income * share[i]);

        let mut l = if sys.statute {
            alternative_tax(s, taxable_full, cg_income, sys.cap)
        } else {
            let tax_full = s.bracket(taxable_full);
            if cg_income > 0.0 {
                let ordinary_agi = np_max(0.0, income - cg_income);
                let taxable_ordinary = np_max(0.0, ordinary_agi - ded - exemption_amount);
                let tax_ordinary = s.bracket(taxable_ordinary);
                let uncapped = np_max(0.0, tax_full - tax_ordinary);
                let capped = np_min(uncapped, cg_income * sys.stacked_rate);
                tax_ordinary + capped
            } else {
                tax_full
            }
        };
        if ne[i] {
            l = 0.0;
        }
        liab[i] = l;

        if ne[i] || nd[i] {
            continue;
        }
        if !(income.is_finite() && l.is_finite()) {
            slow.push(i as i64);
            continue;
        }

        // HawaiiTaxCredits.total_credits_arrays
        let agi = income;
        let n_ex = 1i64.wrapping_add(dp[i]).wrapping_add(s.mfj as i64);
        let clipped = if 0.0 > agi { 0.0 } else { agi }; // py_max(agi, 0.0)
        let t = if s.joint_table { &sys.food_joint } else { &sys.food_single };
        let per_ex = t.amounts[ss_right(&t.ceilings, clipped)];
        let n_ex_f = (if 0 > n_ex { 0 } else { n_ex }) as f64; // py_max(n_ex, 0)
        let food = per_ex * n_ex_f * sys.food_amount_pct;

        let renewable = if agi < 50000.0 || agi > 300000.0 {
            0.0
        } else if agi < 100000.0 {
            0.02 * 1500.0
        } else if agi < 200000.0 {
            0.02 * 2500.0
        } else {
            0.02 * 3500.0
        };

        let cc = if dp[i] == 0 {
            0.0
        } else {
            let pct = sys.care.percent(agi);
            let children = match cch {
                Some(v) => v[i],
                None => dp[i] as f64,
            };
            let earned = match cer {
                Some(v) => v[i],
                None => f64::INFINITY,
            };
            sys.care.expenses(children, earned, agi) * pct
        };

        let renters = (if agi < sys.renters.income_limit { sys.renters.per_exemption * rex[i] } else { 0.0 })
            * sys.renters.takeup;

        let refundable = food + renters + cc;
        let nonrefundable = if l < renewable { l } else { renewable }; // py_min(renewable, tax)
        credits[i] = refundable + nonrefundable;
        child_care[i] = cc;
    }
    Ok(Liabilities { before_credits: liab, credits, child_care, slow })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_min_max_nan_and_zero() {
        assert!(np_max(f64::NAN, 1.0).is_nan() && np_max(1.0, f64::NAN).is_nan());
        assert!(np_min(f64::NAN, 1.0).is_nan() && np_min(1.0, f64::NAN).is_nan());
        assert!(np_max(-0.0, 0.0).is_sign_positive() && np_max(0.0, -0.0).is_sign_positive());
        assert!(np_min(-0.0, 0.0).is_sign_negative() && np_min(0.0, -0.0).is_sign_negative());
        assert_eq!(np_max(f64::NEG_INFINITY, 2.0), 2.0);
    }

    #[test]
    fn searchsorted_sides() {
        let v = [0.0, 10.0, 20.0];
        assert_eq!(ss_right(&v, 10.0), 2);
        assert_eq!(ss_left(&v, 10.0), 1);
        assert_eq!(ss_right(&v, f64::NAN), 3);
        assert_eq!(ss_right(&v, f64::NEG_INFINITY), 0);
    }
}
